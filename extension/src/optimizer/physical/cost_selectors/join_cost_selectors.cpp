// SPDX-License-Identifier: Apache-2.0
// Phase-2 Cost-Based Selectors 1 & 2 (strict -std=c++11; ZERO executor/ includes):
//   - Selector 1: JoinOrder (build-side swap) & ResidualBuildGroup grouping
//   - Selector 2: JoinStrategy, SIP Bloom pushdown, & AqeFallbackPolicy population

#include "optimizer/physical/physical_plan_selector.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "planner/gpu_cost_model.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {
namespace physical_selectors {

namespace {

static const int kMaxJoinWalkDepth = 128;
static const uint64_t kDefaultL2Bytes = (4ULL << 20);
static const uint64_t kDefaultSmemBytes = 49152ULL;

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

uint32_t NodeEstRowBytes(const ExecNode &node) {
    if (node.est_stats.populated && node.est_stats.est_row_bytes >= 8u) {
        return node.est_stats.est_row_bytes;
    }
    uint32_t sum = 0u;
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        const size_t w = DuckDbScalarByteWidth(node.output_types[i]);
        sum += (w > 0u) ? static_cast<uint32_t>(w) : 24u;
    }
    return (sum >= 8u) ? sum : 16u;
}

bool IsEquiComparison(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_EQUAL ||
           cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
}

bool IsRangeComparison(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_LESSTHAN ||
           cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_GREATERTHAN ||
           cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO;
}

bool HasAnyEquiCondition(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if (IsEquiComparison(node.join_conditions[i].comparison)) {
            return true;
        }
    }
    return false;
}

bool HasAnyRangeCondition(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if (IsRangeComparison(node.join_conditions[i].comparison)) {
            return true;
        }
    }
    return false;
}

bool HasNonEquiOrResidualPredicate(const ExecNode &node) {
    if (node.kind == ExecNodeKind::ANY_JOIN) {
        return true;
    }
    if (node.join_predicate != nullptr) {
        return true;
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if (!IsEquiComparison(node.join_conditions[i].comparison)) {
            return true;
        }
    }
    return false;
}

bool IsScalarFixedWidthEquiKeyType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    case LogicalTypeId::DECIMAL:
        return lt.InternalType() != PhysicalType::INT128;
    default:
        return false;
    }
}

bool HasScalarFixedWidthEquiKey(const ExecNode &node) {
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExecJoinCondSpec &cond = node.join_conditions[i];
        if (!IsEquiComparison(cond.comparison)) {
            continue;
        }
        if (cond.left && cond.right &&
            IsScalarFixedWidthEquiKeyType(cond.left->return_type) &&
            IsScalarFixedWidthEquiKeyType(cond.right->return_type)) {
            return true;
        }
    }
    return false;
}

bool IsBuildOnLeftByJoinType(const ExecNode &node) {
    if (node.phys_plan.swap_join_sides) {
        return true;
    }
    return node.join_type == JoinType::RIGHT ||
           node.join_type == JoinType::RIGHT_SEMI ||
           node.join_type == JoinType::RIGHT_ANTI;
}

bool IsSemiAntiDedupType(JoinType jt) {
    return jt == JoinType::SEMI || jt == JoinType::ANTI ||
           jt == JoinType::RIGHT_SEMI || jt == JoinType::RIGHT_ANTI ||
           jt == JoinType::MARK;
}

bool IsSipEligibleJoinType(JoinType jt) {
    return jt == JoinType::INNER || jt == JoinType::SEMI ||
           jt == JoinType::RIGHT_SEMI || jt == JoinType::RIGHT;
}

void RunSelector1Recursive(ExecNode &node,
                           const GpuHardwareCostProfile &hw,
                           ExecutionTier /*tier*/,
                           uint32_t &next_residual_group_id,
                           PhysicalPlanSelectionReport &report,
                           int depth) {
    if (depth > kMaxJoinWalkDepth) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            RunSelector1Recursive(*node.children[c], hw, ExecutionTier::Tier2Spec,
                                  next_residual_group_id, report, depth + 1);
        }
    }

    node.phys_plan.swap_join_sides = false;
    node.phys_plan.residual_build_group_id = 0u;

    if (node.children.size() < 2u || !node.children[0] || !node.children[1]) {
        return;
    }
    if (node.kind != ExecNodeKind::COMPARISON_JOIN &&
        node.kind != ExecNodeKind::CROSS_PRODUCT &&
        node.kind != ExecNodeKind::ANY_JOIN) {
        return;
    }

    const ExecNode &lhs = *node.children[0];
    const ExecNode &rhs = *node.children[1];
    const uint64_t left_rows = NodeEstRows(lhs);
    const uint64_t right_rows = NodeEstRows(rhs);
    const uint32_t left_bpr = NodeEstRowBytes(lhs);
    const uint32_t right_bpr = NodeEstRowBytes(rhs);
    const uint32_t num_keys =
        std::max<uint32_t>(1u, static_cast<uint32_t>(node.join_conditions.size()));

    // Selector 1a: Cost-guided build-side swap strictly on symmetric join types
    // (`INNER` and `CROSS_PRODUCT` ONLY, matching `aqe_fallback.allow_side_swap`).
    const bool is_inner_or_cross =
        (node.kind == ExecNodeKind::CROSS_PRODUCT) ||
        (node.kind == ExecNodeKind::COMPARISON_JOIN && node.join_type == JoinType::INNER);

    if (is_inner_or_cross) {
        if (ShouldSwapJoinBuildSideForGpu(hw, left_rows, right_rows, left_bpr, right_bpr,
                                          num_keys)) {
            node.phys_plan.swap_join_sides = true;
            ++report.joins_swapped;
        }
    }

    // Selector 1b: ResidualBuildGroup assignment for chained non-equi/residual joins
    // along star dimension spines, attaching to the smaller build group.
    if (HasNonEquiOrResidualPredicate(node)) {
        const bool build_is_left = IsBuildOnLeftByJoinType(node);
        const ExecNode &probe_child = build_is_left ? rhs : lhs;
        const uint64_t build_rows = build_is_left ? left_rows : right_rows;
        const uint64_t probe_rows = build_is_left ? right_rows : left_rows;

        if (ShouldUseResidualJoinBuildGroupRewrite(hw, build_rows, probe_rows) ||
            probe_child.phys_plan.residual_build_group_id > 0u) {
            if (probe_child.phys_plan.residual_build_group_id > 0u) {
                node.phys_plan.residual_build_group_id =
                    probe_child.phys_plan.residual_build_group_id;
            } else {
                ++next_residual_group_id;
                node.phys_plan.residual_build_group_id = next_residual_group_id;
                ++report.residual_build_groups;
            }
        }
    }
}

void RunSelector2Recursive(ExecNode &node,
                           const GpuHardwareCostProfile &hw,
                           ExecutionTier tier,
                           const std::string &forced_variant,
                           PhysicalPlanSelectionReport &report,
                           int depth) {
    if (depth > kMaxJoinWalkDepth) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            RunSelector2Recursive(*node.children[c], hw, tier, forced_variant, report, depth + 1);
        }
    }

    node.phys_plan.use_sip_bloom = false;
    node.opt_prefer_sip_pushdown = false;

    const bool is_join =
        node.kind == ExecNodeKind::COMPARISON_JOIN || node.kind == ExecNodeKind::ANY_JOIN ||
        node.kind == ExecNodeKind::CROSS_PRODUCT || node.kind == ExecNodeKind::DELIM_JOIN ||
        node.kind == ExecNodeKind::ASOF_JOIN;
    if (!is_join) {
        return;
    }

    AqeFallbackPolicy &aqe = node.phys_plan.aqe_fallback;
    aqe.allowed_join_strategies.clear();
    aqe.allow_hash_partition_fallback = true;
    aqe.allow_spill_to_host = true;
    aqe.allow_morsel_chunking = true;
    aqe.allow_tier1_downgrade = true;
    aqe.allow_side_swap = false;
    aqe.allow_runtime_sip = false;

    const uint64_t l2 = (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : kDefaultL2Bytes;

    // 1. ASOF_JOIN (Tier-1 J8 radix sort + binary search)
    if (node.kind == ExecNodeKind::ASOF_JOIN) {
        node.phys_plan.join_strategy = JoinStrategy::AsofJoin;
        node.phys_plan.selected_variant = "join.j8_asof";
        aqe.allowed_join_strategies.push_back(JoinStrategy::AsofJoin);
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        return;
    }

    // 2. DELIM_JOIN
    if (node.kind == ExecNodeKind::DELIM_JOIN) {
        node.phys_plan.join_strategy = JoinStrategy::DelimJoin;
        node.phys_plan.selected_variant = "join.j2_chained";
        aqe.allowed_join_strategies.push_back(JoinStrategy::DelimJoin);
        aqe.allowed_join_strategies.push_back(JoinStrategy::HashJoinMaterialized);
        aqe.allowed_join_strategies.push_back(JoinStrategy::HashJoinPartitioned);
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        return;
    }

    // 3. CROSS_PRODUCT / ANY_JOIN / pure non-equi COMPARISON_JOIN
    const bool has_equi =
        (node.kind == ExecNodeKind::COMPARISON_JOIN) && HasAnyEquiCondition(node);
    if (!has_equi) {
        node.phys_plan.join_strategy = JoinStrategy::NestedLoopOrRangeJoin;
        if (node.kind == ExecNodeKind::COMPARISON_JOIN && HasAnyRangeCondition(node)) {
            node.phys_plan.selected_variant = "join.j7_sort_merge_range";
        } else {
            node.phys_plan.selected_variant = "join.j5_range_nlj";
        }
        aqe.allow_side_swap = (node.kind == ExecNodeKind::CROSS_PRODUCT);
        aqe.allowed_join_strategies.push_back(JoinStrategy::NestedLoopOrRangeJoin);
        aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
        aqe.row_count_trigger = std::max<uint64_t>(65536ULL, NodeEstRows(node) * 2ULL);
        return;
    }

    // 4. Equi COMPARISON_JOIN
    uint64_t left_rows = 65536ULL;
    uint64_t right_rows = 65536ULL;
    uint32_t left_bpr = 16u;
    uint32_t right_bpr = 16u;
    if (node.children.size() >= 2u && node.children[0] && node.children[1]) {
        left_rows = NodeEstRows(*node.children[0]);
        right_rows = NodeEstRows(*node.children[1]);
        left_bpr = NodeEstRowBytes(*node.children[0]);
        right_bpr = NodeEstRowBytes(*node.children[1]);
    }
    const bool build_is_left = IsBuildOnLeftByJoinType(node);
    const uint64_t build_rows = build_is_left ? left_rows : right_rows;
    const uint64_t probe_rows = build_is_left ? right_rows : left_rows;
    const uint32_t build_bpr = build_is_left ? left_bpr : right_bpr;
    const uint32_t num_keys =
        std::max<uint32_t>(1u, static_cast<uint32_t>(node.join_conditions.size()));
    const bool scalar_fixed_equi = HasScalarFixedWidthEquiKey(node);
    const bool semi_anti_dedup = IsSemiAntiDedupType(node.join_type);
    const bool sip_type_ok = IsSipEligibleJoinType(node.join_type);

    const uint64_t build_entry_bytes = static_cast<uint64_t>(build_bpr) + 16ULL;
    const uint64_t build_ht_bytes = cost_detail::ScaleBytesU64(
        cost_detail::SaturatingMulU64(std::max<uint64_t>(1ULL, build_rows), build_entry_bytes),
        2.2);

    const uint64_t smem_cap =
        std::max<uint64_t>(static_cast<uint64_t>(hw.max_shared_mem_bytes), kDefaultSmemBytes);
    const bool smem_broadcast_ok =
        (tier == ExecutionTier::Tier2Spec) && !semi_anti_dedup &&
        !HasNonEquiOrResidualPredicate(node) && build_rows > 0ULL && build_rows <= 4096ULL &&
        build_ht_bytes <= cost_detail::SaturatingMulU64(smem_cap, 4ULL);

    const bool radix_j3_preferred =
        ShouldUsePartitionedZeroMatJoin(hw, build_rows, build_bpr, probe_rows) ||
        (build_ht_bytes > (l2 / 2ULL) && probe_rows >= 65536ULL);

    const bool sip_beneficial =
        forced_variant.empty() && (tier == ExecutionTier::Tier2Spec) && sip_type_ok &&
        scalar_fixed_equi &&
        !ShouldBypassHeavyJoinSetupForSmallBranch(hw, build_rows, probe_rows, num_keys) &&
        EvaluateSipPushdownBenefit(hw, build_rows, probe_rows);

    node.phys_plan.use_sip_bloom = sip_beneficial;
    node.opt_prefer_sip_pushdown = sip_beneficial;
    if (sip_beneficial) {
        ++report.sip_blooms_selected;
    }

    // Strategy selection strictly honors Tier1Base (never picking J1 broadcast or SIP/ZeroMat).
    if (tier == ExecutionTier::Tier1Base) {
        if (radix_j3_preferred) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
            node.phys_plan.selected_variant = "join.j3_radix_partitioned";
        } else {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j2_chained";
        }
    } else {
        if (smem_broadcast_ok && forced_variant != "join.j2_chained" &&
            forced_variant != "join.j3_radix_partitioned") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j1_broadcast";
        } else if (sip_beneficial && forced_variant.empty()) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinSipPushdown;
            node.phys_plan.selected_variant =
                radix_j3_preferred ? "join.j3_radix_partitioned" : "join.j2_chained";
        } else if (radix_j3_preferred) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
            node.phys_plan.selected_variant = "join.j3_radix_partitioned";
        } else {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j2_chained";
        }
    }

    // Honor explicit join forced_variant under allowed tier.
    if (!forced_variant.empty()) {
        if (forced_variant == "join.j1_broadcast" && tier == ExecutionTier::Tier2Spec) {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = "join.j1_broadcast";
        } else if (forced_variant == "join.j2_chained" || forced_variant == "join.j2_chained_probe") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
            node.phys_plan.selected_variant = forced_variant;
        } else if (forced_variant == "join.j3_radix_partitioned") {
            node.phys_plan.join_strategy = JoinStrategy::HashJoinPartitioned;
            node.phys_plan.selected_variant = "join.j3_radix_partitioned";
        }
    }

    // Populate AQE fallback policy:
    // `allow_side_swap` is STRICTLY true ONLY for INNER / CROSS.
    aqe.allow_side_swap =
        (node.join_type == JoinType::INNER);
    aqe.allow_runtime_sip =
        (tier == ExecutionTier::Tier2Spec) && sip_type_ok && scalar_fixed_equi;
    aqe.vram_trigger_bytes = std::max<uint64_t>(l2, build_ht_bytes * 2ULL);
    aqe.row_count_trigger = std::max<uint64_t>(65536ULL, build_rows * 4ULL);

    aqe.allowed_join_strategies.push_back(JoinStrategy::HashJoinMaterialized);
    aqe.allowed_join_strategies.push_back(JoinStrategy::HashJoinPartitioned);
    if (tier == ExecutionTier::Tier2Spec) {
        if (sip_type_ok && scalar_fixed_equi) {
            aqe.allowed_join_strategies.push_back(JoinStrategy::HashJoinSipPushdown);
        }
        if (!HasNonEquiOrResidualPredicate(node)) {
            aqe.allowed_join_strategies.push_back(JoinStrategy::HashJoinZeroMatStar);
        }
    }
}

} // namespace

void RunSelector1JoinOrderAndResidualGroup(ExecNode &root,
                                           const GpuHardwareCostProfile &hw,
                                           ExecutionTier tier,
                                           PhysicalPlanSelectionReport &report) {
    uint32_t next_residual_group_id = 0u;
    RunSelector1Recursive(root, hw, tier, next_residual_group_id, report, 0);
}

void RunSelector2JoinStrategyAndSip(ExecNode &root,
                                    const GpuHardwareCostProfile &hw,
                                    ExecutionTier tier,
                                    const std::string &forced_variant,
                                    PhysicalPlanSelectionReport &report) {
    RunSelector2Recursive(root, hw, tier, forced_variant, report, 0);
}

} // namespace physical_selectors
} // namespace tenzza
} // namespace duckdb
