// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Scalar dictionary and composite distinct route selection changes: MITNAR-1.0, TenzzaLab 2026.
// Phase-2 Cost-Based Selectors 3 & 5 (strict -std=c++11; ZERO executor/ includes):
//   - Selector 3: AggStrategy, Star-ZeroMat hint, & AqeFallbackPolicy agg candidates
//   - Selector 5: Top-down Pipeline Stage slicing & FusionBoundary classification
// SC-08 compliant (uses CanonicalFuncName; zero raw StringUtil::Lower on function.name).

#include "optimizer/physical/physical_plan_selector.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_fusion_boundary_planner.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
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

struct UnifiedStarZeroMatEval {
    bool is_star_candidate;
    bool approved;
    double cost_fused_ms;
    double cost_mat_agg_ms;
    std::string mat_strategy_label;

    UnifiedStarZeroMatEval()
        : is_star_candidate(false),
          approved(false),
          cost_fused_ms(0.0),
          cost_mat_agg_ms(0.0) {}
};

// Evaluates Fused StarZeroMat vs Materialized Join + Upstream Selected Agg on a single
// unified latency-cost scale (ms): HBM materialization traffic / est_hbm_bw + L2-miss &
// atomic write amplification + kernel launch overhead.
void EvaluateUnifiedStarZeroMatCostMs(const GpuHardwareCostProfile &hw,
                                      const StarZeroMatCostInput &zm,
                                      AggStrategy upstream_strategy,
                                      const std::string &upstream_variant,
                                      UnifiedStarZeroMatEval &out) {
    const double hbm_bytes_per_ms = std::max(50.0, hw.est_hbm_bw_gbps) * 1.0e6;
    const double l2_bytes = static_cast<double>(
        (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : (4ULL << 20));
    const double kLaunchMs = 0.015;
    const double p_rows = static_cast<double>(std::max<uint64_t>(1ULL, zm.probe_rows));
    const double b_rows = static_cast<double>(std::max<uint64_t>(1ULL, zm.total_build_rows));
    const uint64_t mat_rows_u64 =
        (zm.est_join_out_rows > 0ULL && zm.est_join_out_rows < zm.probe_rows)
            ? zm.est_join_out_rows
            : std::max<uint64_t>(1ULL, zm.probe_rows);
    const double m_rows = static_cast<double>(mat_rows_u64);
    const double dims = static_cast<double>(std::max<uint32_t>(1u, zm.num_dimension_joins));

    const double build_ht_bytes = b_rows * 40.0;
    const double build_ms = (build_ht_bytes * 1.2) / hbm_bytes_per_ms + dims * kLaunchMs;

    const double probe_read_fused =
        p_rows * (16.0 + ((zm.num_dimension_joins >= 2u) ? (dims * 16.0) : 8.0));
    const double probe_read_mat = p_rows * (16.0 + dims * 8.0);
    const double mat_bytes = (zm.num_group_keys == 0u)
                                 ? (p_rows * dims * 24.0)
                                 : (m_rows * (24.0 + 16.0 * (dims - 1.0)));

    if (zm.num_group_keys == 0u) {
        const double multi_stage_pen =
            (zm.num_dimension_joins >= 3u) ? (p_rows * (dims - 2.0) * 24.0) : 0.0;
        const double l2_press_pen =
            (build_ht_bytes > l2_bytes * 4.0) ? (build_ht_bytes * 0.25) : 0.0;
        const double inline_agg_bytes = m_rows * 0.5 + multi_stage_pen + l2_press_pen;
        out.cost_fused_ms =
            build_ms + (probe_read_fused + inline_agg_bytes) / hbm_bytes_per_ms + kLaunchMs;
        out.mat_strategy_label = "mat_join+ungrouped_agg";
        out.cost_mat_agg_ms = build_ms +
                              (probe_read_mat + mat_bytes + m_rows * 8.0) / hbm_bytes_per_ms +
                              (dims * 2.0 + 1.0) * kLaunchMs;
        return;
    }

    const uint32_t na_u32 = std::max<uint32_t>(1u, zm.num_aggs);
    const double na = static_cast<double>(na_u32);
    const uint64_t eff_ndv = std::max<uint64_t>(1ULL, zm.est_ndv);
    const bool unverified_fact_keys = (!zm.all_keys_bounded_by_dim && !zm.ndv_is_verified);
    // Conservative risk cardinality & surviving rows when group keys are unverified fact columns.
    const uint64_t risk_ndv =
        unverified_fact_keys
            ? std::max<uint64_t>(
                  eff_ndv,
                  std::min<uint64_t>(std::max<uint64_t>(1ULL, zm.probe_rows / 4ULL), 524288ULL))
            : eff_ndv;
    const double risk_m_rows =
        unverified_fact_keys
            ? std::max(m_rows, p_rows * 0.25)
            : std::max(m_rows, static_cast<double>(std::min<uint64_t>(eff_ndv, zm.probe_rows)));
    const double ht_slot_bytes = 48.0 + static_cast<double>(std::max<uint32_t>(32u, zm.agg_slot_bytes));
    const double agg_ht_bytes = 2.0 * static_cast<double>(risk_ndv) * ht_slot_bytes;
    const double l2_half = std::max(1.0, l2_bytes * 0.5);

    const uint64_t smem_stride = 4ULL + 24ULL * static_cast<uint64_t>(na_u32);
    const uint64_t smem_slots =
        std::max<uint64_t>(4ULL, std::min<uint64_t>(128ULL, 8192ULL / smem_stride));
    const double smem_miss_rate =
        (risk_ndv <= smem_slots)
            ? 0.05
            : std::max(0.05, std::min(0.99, 1.0 - static_cast<double>(smem_slots) /
                                                      static_cast<double>(risk_ndv)));
    double atomic_b = 6.0 + 3.0 * na;
    if (agg_ht_bytes > l2_half) {
        const double l2_miss_frac = 1.0 - (l2_half / agg_ht_bytes);
        atomic_b += l2_miss_frac * 96.0;
    }
    const double multi_key_b =
        (zm.num_group_keys > 1u)
            ? (risk_m_rows * static_cast<double>(zm.num_group_keys) * 48.0)
            : 0.0;
    // Inline ZeroMat has no dict-lifting and pays flat multi-table string dereference overhead.
    const double varchar_b = zm.has_varchar_group_key ? (p_rows * 48.0 + m_rows * 96.0) : 0.0;
    const double build_spill_b =
        (build_ht_bytes > l2_half)
            ? (p_rows * 32.0 + build_ht_bytes * 0.5)
            : ((build_ht_bytes > l2_bytes * 0.25) ? (build_ht_bytes * 0.25) : 0.0);
    const double inline_agg_bytes =
        risk_m_rows * smem_miss_rate * atomic_b + multi_key_b + varchar_b + build_spill_b +
        agg_ht_bytes;
    out.cost_fused_ms =
        build_ms + (probe_read_fused + inline_agg_bytes) / hbm_bytes_per_ms + kLaunchMs;

    const double ded_ht_bytes = static_cast<double>(eff_ndv) * ht_slot_bytes;
    double agg_bytes = m_rows * 20.0 + ded_ht_bytes;
    double agg_launch_ms = 2.0 * kLaunchMs;
    if (upstream_strategy == AggStrategy::HashGroupedPartitioned) {
        out.mat_strategy_label = "mat_join+radix_agg";
        agg_bytes = m_rows * 32.0 + ded_ht_bytes;
        agg_launch_ms = 3.0 * kLaunchMs;
    } else if (upstream_variant == "agg.a1_smem_direct" ||
               upstream_variant == "agg.a2_smem_spill") {
        out.mat_strategy_label = "mat_join+smem_agg";
        agg_bytes = m_rows * 16.0 + ded_ht_bytes;
        agg_launch_ms = 2.0 * kLaunchMs;
    } else {
        out.mat_strategy_label = "mat_join+global_agg";
    }
    out.cost_mat_agg_ms = build_ms +
                          (probe_read_mat + mat_bytes + agg_bytes) / hbm_bytes_per_ms +
                          dims * 2.0 * kLaunchMs + agg_launch_ms;
}

void EvaluateUnifiedGroupedAggCostMs(const GpuHardwareCostProfile &hw,
                                     uint64_t input_rows,
                                     uint64_t est_ndv,
                                     uint32_t slot_bytes,
                                     double &global_ms_out,
                                     double &radix_ms_out) {
    const double hbm_bytes_per_ms = std::max(50.0, hw.est_hbm_bw_gbps) * 1.0e6;
    const double l2_bytes = static_cast<double>(
        (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : (4ULL << 20));
    const double l2_half = std::max(1.0, l2_bytes * 0.5);
    const double in_r = static_cast<double>(std::max<uint64_t>(1ULL, input_rows));
    const double ndv_d = static_cast<double>(std::max<uint64_t>(1ULL, est_ndv));
    const double eff_slot = static_cast<double>(std::max<uint32_t>(16u, slot_bytes));
    const double ht_bytes = 2.0 * ndv_d * eff_slot;

    double update_b = (est_ndv <= 4096ULL) ? 2.0 : 8.0;
    if (ht_bytes > l2_half) {
        const double l2_miss = 1.0 - (l2_half / ht_bytes);
        update_b = 8.0 + 72.0 * l2_miss;
    }
    global_ms_out = (in_r * (16.0 + update_b) + ht_bytes) / hbm_bytes_per_ms + 0.0525;
    radix_ms_out = (in_r * 40.0 + ht_bytes) / hbm_bytes_per_ms + 0.1225;
}

bool HasNarrow32GroupKey(const ExecNode &node) {
    if (node.groups.size() != 1u || !node.groups[0]) {
        return false;
    }
    const size_t w = DuckDbScalarByteWidth(node.groups[0]->return_type);
    return w > 0u && w <= 4u;
}

bool ShouldMarkStarZeroMatOnAgg(const GpuHardwareCostProfile &hw,
                                const ExecNode &agg_node,
                                std::vector<ExecNode *> &star_joins_out,
                                bool allow_post_join_filter = false,
                                UnifiedStarZeroMatEval *eval_out = nullptr) {
    star_joins_out.clear();
    if (eval_out != nullptr) {
        *eval_out = UnifiedStarZeroMatEval();
    }
    if (!IsAggEligibleForStarZeroMatShape(agg_node)) {
        return false;
    }
    const bool upstream_blocks_zeromat =
        !agg_node.groups.empty() &&
        (agg_node.phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned ||
         agg_node.phys_plan.agg_strategy == AggStrategy::ChunkedVarcharGrouped ||
         agg_node.phys_plan.agg_strategy == AggStrategy::RollupFromCachedProducer ||
         agg_node.phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg);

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

    bool all_dims_row_trusted = true;
    DataFeatureTrust dim_trust = DataFeatureTrust::HardDomainBound;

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
        DataFeatureTrust stage_trust = DataFeatureTrust::UnverifiedEstimate;
        uint64_t stage_build_bound = stage_build_rows;
        if (build_child->est_stats.populated && build_child->est_stats.from_runtime_aqe) {
            stage_trust = DataFeatureTrust::BuildSideMeasured;
            stage_build_bound = build_child->est_stats.est_rows;
        } else if (build_child->est_stats.populated &&
                   build_child->est_stats.row_count_trust != DataFeatureTrust::UnverifiedEstimate) {
            stage_trust = build_child->est_stats.row_count_trust;
            stage_build_bound = (build_child->est_stats.exact_row_upper_bound > 0ULL)
                                    ? build_child->est_stats.exact_row_upper_bound
                                    : stage_build_rows;
        }
        if (stage_trust == DataFeatureTrust::UnverifiedEstimate) {
            all_dims_row_trusted = false;
        } else if (stage_trust == DataFeatureTrust::BuildSideMeasured ||
                   (stage_trust == DataFeatureTrust::StorageMetadataExact &&
                    dim_trust == DataFeatureTrust::HardDomainBound)) {
            dim_trust = stage_trust;
        }
        for (size_t i = 0u; i < build_child->output_bindings.size(); ++i) {
            build_bindings.insert(PackAggBindingKey(build_child->output_bindings[i]));
        }
        const uint64_t checked_stage_build_rows =
            (stage_trust != DataFeatureTrust::UnverifiedEstimate &&
             stage_trust != DataFeatureTrust::BuildSideMeasured && stage_build_bound > 0ULL)
                ? std::max<uint64_t>(stage_build_rows, stage_build_bound)
                : stage_build_rows;
        if (stage_build_bound == 0ULL || stage_build_bound > 1048576ULL ||
            checked_stage_build_rows > 1048576ULL) {
            dim_domain_valid = false;
        } else if (dim_domain_valid) {
            if (dim_domain_bound > 1048576ULL / checked_stage_build_rows) {
                dim_domain_valid = false;
            } else {
                dim_domain_bound *= checked_stage_build_rows;
            }
        }
        star_joins_out.push_back(cur);
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        total_build_rows = (checked_stage_build_rows > max_u64 - total_build_rows)
                               ? max_u64
                               : (total_build_rows + checked_stage_build_rows);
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

    uint64_t agg_proven_bound = 0ULL;
    const DataFeatureTrust agg_key_trust = ResolveDataFeatureTrust(agg_node, &agg_proven_bound);
    const bool dim_bounded_trusted = all_dim && dim_domain_valid && all_dims_row_trusted;
    const bool trust_ok =
        agg_node.groups.empty()
            ? all_dims_row_trusted
            : ((agg_key_trust != DataFeatureTrust::UnverifiedEstimate && all_dims_row_trusted) ||
               dim_bounded_trusted);

    zm.all_keys_bounded_by_dim = all_dim && all_dims_row_trusted;
    zm.ndv_is_verified = trust_ok;
    if (!agg_node.groups.empty()) {
        const bool agg_measured =
            agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe;
        if (agg_measured) {
            zm.est_ndv = (agg_node.est_stats.est_ndv > 0ULL)
                             ? agg_node.est_stats.est_ndv
                             : std::max<uint64_t>(1ULL, NodeEstRows(agg_node));
        } else {
            uint64_t proven_ndv = 0ULL;
            if (agg_key_trust != DataFeatureTrust::UnverifiedEstimate && agg_proven_bound > 0ULL) {
                proven_ndv = agg_proven_bound;
            }
            if (dim_bounded_trusted && dim_domain_bound > 0ULL) {
                proven_ndv = (proven_ndv > 0ULL)
                                 ? std::min<uint64_t>(proven_ndv, dim_domain_bound)
                                 : dim_domain_bound;
            }
            if (proven_ndv > 0ULL) {
                zm.est_ndv = proven_ndv;
            } else {
                zm.ndv_is_verified = false;
                zm.est_ndv = (agg_node.est_stats.populated && agg_node.est_stats.est_ndv > 0ULL)
                                 ? agg_node.est_stats.est_ndv
                                 : std::max<uint64_t>(1ULL, NodeEstRows(agg_node));
            }
        }
    }

    UnifiedStarZeroMatEval local_eval;
    local_eval.is_star_candidate = true;
    EvaluateUnifiedStarZeroMatCostMs(hw, zm, agg_node.phys_plan.agg_strategy,
                                     agg_node.phys_plan.selected_variant, local_eval);
    // Law 3 Conservative Gate + Monotonic Non-Overwrite Invariant:
    // HashJoinZeroMatStar is Class B (DataFeatureDependent): NEVER activate on UnverifiedEstimate.
    const bool safety_ok =
        zm.ndv_is_verified && !upstream_blocks_zeromat && EvaluateStarZeroMatBenefit(hw, zm);
    const bool cost_ok = (local_eval.cost_fused_ms < local_eval.cost_mat_agg_ms);
    local_eval.approved = safety_ok && cost_ok;
    if (eval_out != nullptr) {
        *eval_out = local_eval;
    }
    if (!local_eval.approved) {
        star_joins_out.clear();
        return false;
    }
    (void)dim_trust;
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
    if (node.phys_plan.shape_encoding_policy == "zeromat_shape") {
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
    }
    if (node.phys_plan.distribution_policy == "zeromat_dim_bounded") {
        node.phys_plan.distribution_policy = "zeromat_rejected_high_ndv";
    }
    if (node.phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar) {
        node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
        if (node.phys_plan.join_dispatch == JoinDispatchKind::ZeroMatStar) {
            node.phys_plan.join_dispatch = JoinDispatchKind::StandardHashJoin;
        }
        if (node.phys_plan.selected_variant == "join.partitioned_zeromat") {
            node.phys_plan.selected_variant = "join.j2_chained";
        }
    }
    if (node.phys_plan.agg_dispatch == AggDispatchKind::StarJoinAgg) {
        node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
    }
    node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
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

// Law 3 Conservative Gate: Class-B fixed-capacity agg fast paths (`agg.a1_smem_direct`,
// `agg.a2_smem_spill`, `agg.a7_bloom_topk`, `LocalDictTopN`) require a proven trust source
// (`HardDomainBound`, `StorageMetadataExact`, or `BuildSideMeasured`) — NEVER UnverifiedEstimate.
bool HasVerifiedOrBoundedGroupNdv(const ExecNode &agg_node,
                                  DataFeatureTrust &trust_out,
                                  uint64_t &proven_bound_out) {
    proven_bound_out = 0ULL;
    trust_out = ResolveDataFeatureTrust(agg_node, &proven_bound_out);
    return trust_out != DataFeatureTrust::UnverifiedEstimate;
}

bool IsVarcharCaseEnumCandidate(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery()) {
        return false;
    }
    const Expression *case_expr = &expr;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.children.size() != 1u || !fn.children[0] || !fn.PropagatesNullValues() ||
            fn.HasParameter() ||
            !StringUtil::StartsWith(CanonicalFuncName(fn), "__internal_compress_string_")) {
            return false;
        }
        case_expr = fn.children[0].get();
    }
    if (case_expr->GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        case_expr->return_type.id() != LogicalTypeId::VARCHAR ||
        !IsBinaryVarcharType(case_expr->return_type) ||
        case_expr->IsVolatile() || case_expr->HasSubquery()) {
        return false;
    }
    const BoundCaseExpression &ce = case_expr->Cast<BoundCaseExpression>();
    if (ce.case_checks.empty() || ce.case_checks.size() > 63u) {
        return false;
    }
    auto branch_ok = [](const Expression *br) -> bool {
        if (br == nullptr) return true;
        if (br->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &v = br->Cast<BoundConstantExpression>().value;
        return v.IsNull() ||
               (v.type().id() == LogicalTypeId::VARCHAR && IsBinaryVarcharType(br->return_type));
    };
    for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
        if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr ||
            !branch_ok(ce.case_checks[i].then_expr.get())) {
            return false;
        }
    }
    return branch_ok(ce.else_expr.get());
}

bool HasCaseEnumVarcharGroupKey(const ExecNode &agg_node) {
    if (agg_node.groups.empty() || agg_node.is_two_stage_gpu_agg) {
        return false;
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] && IsVarcharCaseEnumCandidate(*agg_node.groups[k])) {
            return true;
        }
    }
    if (agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }
    const ExecNode &ch = *agg_node.children[0];
    if (ch.kind != ExecNodeKind::PROJECTION || ch.is_scalar_subquery_error_guard ||
        !ch.projection_map.empty() || ch.children.size() != 1u || !ch.children[0] ||
        ch.expressions.empty() || ch.expressions.size() != ch.output_bindings.size() ||
        ch.output_types.size() != ch.expressions.size()) {
        return false;
    }
    std::unordered_map<uint64_t, size_t> proj_bmap;
    proj_bmap.reserve(ch.output_bindings.size());
    for (size_t s = 0u; s < ch.output_bindings.size(); ++s) {
        proj_bmap[PackAggBindingKey(ch.output_bindings[s])] = s;
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k]) continue;
        const Expression &ke = *agg_node.groups[k];
        size_t ps = ch.expressions.size();
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                auto it = proj_bmap.find(PackAggBindingKey(cr.binding));
                if (it != proj_bmap.end()) ps = it->second;
            }
        } else if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            ps = static_cast<size_t>(ke.Cast<BoundReferenceExpression>().index);
        }
        if (ps < ch.expressions.size() && ch.expressions[ps] &&
            ch.expressions[ps]->return_type == ke.return_type &&
            IsVarcharCaseEnumCandidate(*ch.expressions[ps])) {
            return true;
        }
    }
    return false;
}

bool IsPureCountStarUngrouped(const ExecNode &agg_node) {
    if (!agg_node.groups.empty() || agg_node.has_grouping_sets || agg_node.expressions.size() != 1u ||
        !agg_node.expressions[0] ||
        agg_node.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &ba =
        agg_node.expressions[0]->Cast<BoundAggregateExpression>();
    if (ba.IsDistinct() || ba.filter != nullptr) return false;
    const std::string cname = CanonicalFuncName(ba);
    return cname == "count_star" || (cname == "count" && ba.children.empty());
}

void StampAggDispatchAndGate(ExecNode &node,
                             ExecutionTier tier,
                             const std::string &forced_variant,
                             bool has_distinct,
                             bool has_extended_agg,
                             bool has_m4_general,
                             DataFeatureTrust trust,
                             PhysicalPlanSelectionReport &report) {
    const bool has_forced_variant = !forced_variant.empty();
    node.phys_plan.prebuilt_composite_distinct_plan.reset();
    std::shared_ptr<PrebuiltCompositeCountDistinctPlan> comp_plan;
    if (!node.has_grouping_sets && !has_extended_agg && !has_m4_general && has_distinct) {
        if (has_forced_variant) {
            comp_plan = BuildMandatoryCompositeCountDistinctPlan(node);
        } else if (!node.opt_prefer_zeromat_star &&
                   node.phys_plan.agg_strategy != AggStrategy::SubtreeMultiAgg) {
            comp_plan = BuildPrebuiltCompositeCountDistinctPlan(node);
        }
    }
    if (has_forced_variant && comp_plan != nullptr) {
        const CompositeCountDistinctPlan *cp_check =
            comp_plan->direct ? comp_plan->direct.get() : comp_plan->precomputed.get();
        std::string inelig_reason;
        if (cp_check != nullptr &&
            !IsForcedVariantCompatibleWithMandatoryComposite(
                node, *cp_check, tier, forced_variant, &inelig_reason)) {
            if (report.ok) {
                report.ok = false;
                report.error = inelig_reason;
            }
            comp_plan.reset();
        }
    }
    if (node.opt_prefer_zeromat_star) {
        node.phys_plan.agg_dispatch = AggDispatchKind::StarJoinAgg;
    } else if (has_forced_variant && comp_plan != nullptr) {
        SetPrebuiltCompositeCountDistinctPlan(node.phys_plan, std::move(comp_plan));
        node.phys_plan.agg_dispatch = AggDispatchKind::CompositeCountDistinct;
    } else if (node.phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg) {
        node.phys_plan.agg_dispatch = AggDispatchKind::SubtreeMultiAgg;
    } else if (node.has_grouping_sets || has_extended_agg || has_m4_general) {
        node.phys_plan.agg_dispatch = AggDispatchKind::ExtendedOrGroupingSets;
    } else if (comp_plan != nullptr) {
        SetPrebuiltCompositeCountDistinctPlan(node.phys_plan, std::move(comp_plan));
        node.phys_plan.agg_dispatch = AggDispatchKind::CompositeCountDistinct;
    } else if (tier == ExecutionTier::Tier2Spec && !has_forced_variant &&
               !node.phys_plan.fd_stripped_group_indices.empty()) {
        node.phys_plan.agg_dispatch = AggDispatchKind::FdStrippedAgg;
    } else if (node.phys_plan.agg_strategy == AggStrategy::DictLiftedGrouped) {
        node.phys_plan.agg_dispatch = AggDispatchKind::DictLiftedAgg;
    } else if (tier == ExecutionTier::Tier2Spec && IsPureCountStarUngrouped(node) &&
               !node.children.empty() && node.children[0]) {
        const ExecNode &ch = *node.children[0];
        const bool is_tzdb_scan =
            (ch.kind == ExecNodeKind::SEQ_SCAN && ch.bind_data &&
             GetTzdbHandleFromBindData(ch.bind_data.get()) != nullptr);
        const bool has_scan_filter =
            !ch.expressions.empty() || (ch.table_filters && !ch.table_filters->filters.empty());
        if (is_tzdb_scan && !has_scan_filter) {
            node.phys_plan.agg_dispatch = AggDispatchKind::TzdbMetadataCountStar;
        } else if (ch.kind == ExecNodeKind::FILTER ||
                   ((is_tzdb_scan || ch.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) &&
                    has_scan_filter)) {
            node.phys_plan.agg_dispatch = AggDispatchKind::StoreFilteredCountStar;
        } else {
            node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
        }
    } else if (tier == ExecutionTier::Tier2Spec && !has_forced_variant &&
               HasCaseEnumVarcharGroupKey(node)) {
        node.phys_plan.agg_dispatch = AggDispatchKind::CaseEnumAgg;
    } else {
        node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
    }
    node.phys_plan.data_feature_trust = trust;
    node.phys_plan.owner_component = OwnerComponent::OptimizerRoute;
    node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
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

void RunSelector3Recursive(ClientContext *client_ctx,
                           int32_t device_id,
                           ExecNode &node,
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
            RunSelector3Recursive(client_ctx, device_id, *node.children[c], hw, tier,
                                  forced_variant, dag_summary, vram_budget, report, depth + 1);
        }
    }

    node.opt_prefer_zeromat_star = false;
    node.phys_plan.prebuilt_scalar_dict_plan.reset();
    node.phys_plan.prebuilt_composite_distinct_plan.reset();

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
        double global_ms = 0.0;
        double radix_ms = 0.0;
        EvaluateUnifiedGroupedAggCostMs(hw, input_rows, est_ndv, slot_bytes, global_ms, radix_ms);
        if (tier == ExecutionTier::Tier2Spec && has_varchar && all_binary_varchar &&
            node.phys_plan.dict_meta.dict_input_mask != 0ULL) {
            node.phys_plan.agg_strategy = AggStrategy::DictLiftedGrouped;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
            node.phys_plan.shape_encoding_policy = "local_dict";
            node.phys_plan.distribution_policy = "tier1_general";
            node.phys_plan.unified_cost_selected_ms = global_ms;
            node.phys_plan.unified_cost_alt_ms = radix_ms;
            node.phys_plan.unified_cost_alt_strategy = "radix_partitioned_a5";
        } else if (use_l2_radix) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
            node.phys_plan.selected_variant = "agg.a5_radix_partitioned";
            node.phys_plan.shape_encoding_policy = has_varchar ? "fsst" : "scan_filter_proj";
            node.phys_plan.distribution_policy =
                (tier == ExecutionTier::Tier1Base) ? "tier1_general" : "radix_partitioned_a5";
            node.phys_plan.unified_cost_selected_ms = radix_ms;
            node.phys_plan.unified_cost_alt_ms = global_ms;
            node.phys_plan.unified_cost_alt_strategy = "global_hash_a4";
        } else {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
            node.phys_plan.shape_encoding_policy = has_varchar ? "fsst" : "scan_filter_proj";
            node.phys_plan.distribution_policy = "tier1_general";
            node.phys_plan.unified_cost_selected_ms = global_ms;
            node.phys_plan.unified_cost_alt_ms = radix_ms;
            node.phys_plan.unified_cost_alt_strategy = "radix_partitioned_a5";
        }
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedPartitioned);
        if (tier == ExecutionTier::Tier2Spec && has_varchar && all_binary_varchar) {
            aqe.allowed_agg_strategies.push_back(AggStrategy::DictLiftedGrouped);
        }
        node.phys_plan.distinct_dispatch =
            !node.orders.empty() ? DistinctDispatchKind::OrderedDistinctOn
                                 : DistinctDispatchKind::StandardDistinct;
        node.phys_plan.data_feature_trust = ResolveDataFeatureTrust(node);
        node.phys_plan.owner_component = OwnerComponent::OptimizerRoute;
        node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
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
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
            node.phys_plan.distribution_policy = "tier1_general";
            StampAggDispatchAndGate(node, tier, forced_variant, has_distinct,
                                    has_extended_agg, has_m4_general,
                                    DataFeatureTrust::HardDomainBound, report);
            return;
        }
        const bool forced_a3 = (forced_variant == "agg.a3_compressed_preagg");
        if (!has_m4_general && !has_extended_agg && !node.is_two_stage_gpu_agg &&
            (forced_variant.empty() || forced_a3)) {
            std::shared_ptr<ast_analysis::LocalDictPreAggPlanAst> scalar_dict(
                new ast_analysis::LocalDictPreAggPlanAst());
            if (ast_analysis::PlanBoundScalarDictPreAgg(client_ctx, device_id, hw.total_vram_bytes,
                                                        node, forced_a3, *scalar_dict)) {
                node.phys_plan.prebuilt_scalar_dict_plan = std::move(scalar_dict);
                node.phys_plan.agg_strategy = AggStrategy::TwoStageCompressed;
                node.phys_plan.agg_dispatch = AggDispatchKind::LocalDictPreAgg;
                node.phys_plan.selected_variant = "agg.a3_compressed_preagg";
                node.phys_plan.shape_encoding_policy = "local_dict";
                node.phys_plan.distribution_policy = "storage_exact_local_dict";
                node.phys_plan.data_feature_trust = DataFeatureTrust::StorageMetadataExact;
                node.phys_plan.owner_component = OwnerComponent::OptimizerRoute;
                node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
                aqe.allowed_agg_strategies.push_back(AggStrategy::TwoStageCompressed);
                if (!forced_a3) {
                    aqe.allowed_agg_strategies.push_back(AggStrategy::UngroupedFast);
                    aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
                }
                return;
            }
        }
        node.phys_plan.agg_strategy = AggStrategy::UngroupedFast;
        if (forced_variant == "agg.u4_ungrouped") {
            node.phys_plan.selected_variant = "agg.u4_ungrouped";
        } else if (forced_variant == "agg.a4_global_hash") {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        } else if (forced_variant == "agg.a0_tree_rle") {
            node.phys_plan.selected_variant = "agg.a0_tree_rle";
        } else if (!forced_a3 && !has_m4_general && !has_distinct && !has_extended_agg &&
                   !has_varchar_agg_input && ChildIsCompressedScanHint(node)) {
            node.phys_plan.selected_variant = "agg.a0_tree_rle";
        } else {
            node.phys_plan.selected_variant = "agg.u4_ungrouped";
        }
        node.phys_plan.shape_encoding_policy =
            (node.phys_plan.selected_variant == "agg.a0_tree_rle") ? "fixed_comp"
                                                                   : "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        if (forced_variant.empty()) {
            std::vector<ExecNode *> star_joins;
            UnifiedStarZeroMatEval star_eval;
            if (ShouldMarkStarZeroMatOnAgg(hw, node, star_joins, false, &star_eval)) {
                node.opt_prefer_zeromat_star = true;
                node.phys_plan.shape_encoding_policy = "zeromat_shape";
                node.phys_plan.distribution_policy = "zeromat_dim_bounded";
                node.phys_plan.unified_cost_selected_ms = star_eval.cost_fused_ms;
                node.phys_plan.unified_cost_alt_ms = star_eval.cost_mat_agg_ms;
                node.phys_plan.unified_cost_alt_strategy = star_eval.mat_strategy_label;
                ++report.star_zeromat_marked;
                for (size_t i = 0u; i < star_joins.size(); ++i) {
                    if (star_joins[i] != nullptr) {
                        star_joins[i]->phys_plan.join_strategy = JoinStrategy::HashJoinZeroMatStar;
                        star_joins[i]->phys_plan.join_dispatch = JoinDispatchKind::ZeroMatStar;
                        star_joins[i]->phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
                        star_joins[i]->phys_plan.data_feature_trust =
                            ResolveDataFeatureTrust(*star_joins[i]);
                        star_joins[i]->phys_plan.shape_encoding_policy = "zeromat_shape";
                        star_joins[i]->phys_plan.distribution_policy = "zeromat_dim_bounded";
                        star_joins[i]->phys_plan.unified_cost_selected_ms = star_eval.cost_fused_ms;
                        star_joins[i]->phys_plan.unified_cost_alt_ms = star_eval.cost_mat_agg_ms;
                        star_joins[i]->phys_plan.unified_cost_alt_strategy =
                            star_eval.mat_strategy_label;
                    }
                }
            } else if (star_eval.is_star_candidate) {
                node.phys_plan.distribution_policy = "zeromat_rejected_high_ndv";
                node.phys_plan.unified_cost_selected_ms = star_eval.cost_mat_agg_ms;
                node.phys_plan.unified_cost_alt_ms = star_eval.cost_fused_ms;
                node.phys_plan.unified_cost_alt_strategy = "fused_zeromat_star";
            }
        }
        StampAggDispatchAndGate(node, tier, forced_variant, has_distinct,
                                has_extended_agg, has_m4_general,
                                DataFeatureTrust::HardDomainBound, report);
        if (node.opt_prefer_zeromat_star) {
            node.phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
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

    double grouped_global_ms = 0.0;
    double grouped_radix_ms = 0.0;
    EvaluateUnifiedGroupedAggCostMs(hw, input_rows, est_ndv, slot_bytes, grouped_global_ms,
                                    grouped_radix_ms);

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

        node.phys_plan.shape_encoding_policy =
            HasNarrow32GroupKey(node) ? "packed_narrow_key32"
                                      : (has_varchar_key ? "fsst" : "scan_filter_proj");
        node.phys_plan.distribution_policy = "tier1_general";
        if (node.phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned) {
            node.phys_plan.unified_cost_selected_ms = grouped_radix_ms;
            node.phys_plan.unified_cost_alt_ms = grouped_global_ms;
            node.phys_plan.unified_cost_alt_strategy = "global_hash_a4";
        } else {
            node.phys_plan.unified_cost_selected_ms = grouped_global_ms;
            node.phys_plan.unified_cost_alt_ms = grouped_radix_ms;
            node.phys_plan.unified_cost_alt_strategy = "radix_partitioned_a5";
        }

        DataFeatureTrust t1_trust = DataFeatureTrust::UnverifiedEstimate;
        uint64_t t1_bound = 0ULL;
        (void)HasVerifiedOrBoundedGroupNdv(node, t1_trust, t1_bound);
        StampAggDispatchAndGate(node, tier, forced_variant, has_distinct,
                                has_extended_agg, has_m4_general, t1_trust, report);

        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedPartitioned);
        aqe.allowed_agg_strategies.push_back(AggStrategy::ChunkedVarcharGrouped);
        return;
    }

    DataFeatureTrust agg_trust = DataFeatureTrust::UnverifiedEstimate;
    uint64_t proven_ndv_bound = 0ULL;
    const bool ndv_grounded_for_smem =
        HasVerifiedOrBoundedGroupNdv(node, agg_trust, proven_ndv_bound);
    const uint64_t checked_smem_ndv =
        (proven_ndv_bound > 0ULL) ? proven_ndv_bound : est_ndv;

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
            (ndv_grounded_for_smem && checked_smem_ndv > 0ULL && checked_smem_ndv <= 4096ULL)
                ? "agg.a1_smem_direct"
                : "agg.a4_global_hash";
    } else if (node.is_two_stage_gpu_agg && !has_varchar_key) {
        node.phys_plan.agg_strategy = AggStrategy::TwoStageCompressed;
        node.phys_plan.selected_variant =
            (ndv_grounded_for_smem && checked_smem_ndv > 0ULL && checked_smem_ndv <= 4096ULL)
                ? "agg.a1_smem_direct"
                : ((ndv_grounded_for_smem && checked_smem_ndv > 4096ULL &&
                    checked_smem_ndv <= 32768ULL)
                       ? "agg.a2_smem_spill"
                       : "agg.a4_global_hash");
    } else if (has_varchar_key && input_rows >= varchar_chunk_thresh) {
        node.phys_plan.agg_strategy = AggStrategy::ChunkedVarcharGrouped;
        node.phys_plan.selected_variant = "agg.a4_global_hash";
    } else if (!has_varchar_key && !has_hll_ext && !node.has_grouping_sets &&
               ndv_grounded_for_smem && checked_smem_ndv > 0ULL && checked_smem_ndv <= 4096ULL) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant = "agg.a1_smem_direct";
    } else if (!has_varchar_key && !has_hll_ext && !node.has_grouping_sets &&
               ndv_grounded_for_smem && checked_smem_ndv > 4096ULL &&
               checked_smem_ndv <= 32768ULL && !use_l2_radix) {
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

    // Populate two-layer taxonomy & baseline grouped-agg unified latency costs.
    if (node.phys_plan.agg_strategy == AggStrategy::DictLiftedGrouped) {
        node.phys_plan.shape_encoding_policy = "local_dict";
    } else if (node.phys_plan.agg_strategy == AggStrategy::TwoStageCompressed) {
        node.phys_plan.shape_encoding_policy = "fixed_comp";
    } else if (node.phys_plan.selected_variant == "agg.l2_radix_bitmask_distinct") {
        node.phys_plan.shape_encoding_policy = "bitmask_pushdown";
    } else if (HasNarrow32GroupKey(node)) {
        node.phys_plan.shape_encoding_policy = "packed_narrow_key32";
    } else if (has_varchar_key) {
        node.phys_plan.shape_encoding_policy = "fsst";
    } else {
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
    }

    if (node.phys_plan.selected_variant == "agg.a1_smem_direct") {
        node.phys_plan.distribution_policy = "aqe_verified_smem_a1";
    } else if (node.phys_plan.selected_variant == "agg.a2_smem_spill") {
        node.phys_plan.distribution_policy = "aqe_verified_spill_a2";
    } else if (node.phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned) {
        node.phys_plan.distribution_policy = "radix_partitioned_a5";
    } else {
        node.phys_plan.distribution_policy = "tier1_general";
    }

    if (node.phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned) {
        node.phys_plan.unified_cost_selected_ms = grouped_radix_ms;
        node.phys_plan.unified_cost_alt_ms = grouped_global_ms;
        node.phys_plan.unified_cost_alt_strategy = "global_hash_a4";
    } else {
        node.phys_plan.unified_cost_selected_ms = grouped_global_ms;
        node.phys_plan.unified_cost_alt_ms = grouped_radix_ms;
        node.phys_plan.unified_cost_alt_strategy = "radix_partitioned_a5";
    }

    // Star-ZeroMat evaluation under Tier2Spec: unified latency-cost comparison against
    // Materialized Join + Selected Grouped Agg (monotonic non-overwrite invariant).
    if (forced_variant.empty() && !has_distinct && !has_m4_general && !has_extended_agg) {
        std::vector<ExecNode *> star_joins;
        UnifiedStarZeroMatEval star_eval;
        if (ShouldMarkStarZeroMatOnAgg(hw, node, star_joins, false, &star_eval)) {
            node.opt_prefer_zeromat_star = true;
            node.phys_plan.shape_encoding_policy = "zeromat_shape";
            node.phys_plan.distribution_policy = "zeromat_dim_bounded";
            node.phys_plan.unified_cost_selected_ms = star_eval.cost_fused_ms;
            node.phys_plan.unified_cost_alt_ms = star_eval.cost_mat_agg_ms;
            node.phys_plan.unified_cost_alt_strategy = star_eval.mat_strategy_label;
            ++report.star_zeromat_marked;
            for (size_t i = 0u; i < star_joins.size(); ++i) {
                if (star_joins[i] != nullptr) {
                    star_joins[i]->phys_plan.join_strategy = JoinStrategy::HashJoinZeroMatStar;
                    star_joins[i]->phys_plan.join_dispatch = JoinDispatchKind::ZeroMatStar;
                    star_joins[i]->phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
                    star_joins[i]->phys_plan.data_feature_trust =
                        ResolveDataFeatureTrust(*star_joins[i]);
                    star_joins[i]->phys_plan.shape_encoding_policy = "zeromat_shape";
                    star_joins[i]->phys_plan.distribution_policy = "zeromat_dim_bounded";
                    star_joins[i]->phys_plan.unified_cost_selected_ms = star_eval.cost_fused_ms;
                    star_joins[i]->phys_plan.unified_cost_alt_ms = star_eval.cost_mat_agg_ms;
                    star_joins[i]->phys_plan.unified_cost_alt_strategy =
                        star_eval.mat_strategy_label;
                }
            }
            if (agg_trust == DataFeatureTrust::UnverifiedEstimate && !star_joins.empty() &&
                star_joins[0] != nullptr) {
                agg_trust = star_joins[0]->phys_plan.data_feature_trust;
            }
        } else if (star_eval.is_star_candidate) {
            node.phys_plan.distribution_policy = "zeromat_rejected_high_ndv";
            node.phys_plan.unified_cost_selected_ms = star_eval.cost_mat_agg_ms;
            node.phys_plan.unified_cost_alt_ms = star_eval.cost_fused_ms;
            node.phys_plan.unified_cost_alt_strategy = "fused_zeromat_star";
        }
    }

    StampAggDispatchAndGate(node, tier, forced_variant, has_distinct, has_extended_agg,
                            has_m4_general, agg_trust, report);
    if (node.opt_prefer_zeromat_star) {
        node.phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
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
            UnifiedStarZeroMatEval peeled_eval;
            if (!cost_approved && peeled_filter && !upside_down) {
                std::vector<ExecNode *> peeled_star_joins;
                cost_approved =
                    ShouldMarkStarZeroMatOnAgg(hw, node, peeled_star_joins, true, &peeled_eval);
                if (cost_approved) {
                    node.opt_prefer_zeromat_star = true;
                    node.phys_plan.prebuilt_composite_distinct_plan.reset();
                    node.phys_plan.agg_dispatch = AggDispatchKind::StarJoinAgg;
                    node.phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
                    node.phys_plan.shape_encoding_policy = "zeromat_shape";
                    node.phys_plan.distribution_policy = "zeromat_dim_bounded";
                    node.phys_plan.unified_cost_selected_ms = peeled_eval.cost_fused_ms;
                    node.phys_plan.unified_cost_alt_ms = peeled_eval.cost_mat_agg_ms;
                    node.phys_plan.unified_cost_alt_strategy = peeled_eval.mat_strategy_label;
                    for (size_t i = 0u; i < peeled_star_joins.size(); ++i) {
                        if (peeled_star_joins[i] != nullptr) {
                            peeled_star_joins[i]->opt_prefer_zeromat_star = true;
                            peeled_star_joins[i]->phys_plan.join_strategy =
                                JoinStrategy::HashJoinZeroMatStar;
                            peeled_star_joins[i]->phys_plan.join_dispatch =
                                JoinDispatchKind::ZeroMatStar;
                            peeled_star_joins[i]->phys_plan.aot_gate_class =
                                AotGateClass::DataFeatureDependent;
                            peeled_star_joins[i]->phys_plan.data_feature_trust =
                                ResolveDataFeatureTrust(*peeled_star_joins[i]);
                            peeled_star_joins[i]->phys_plan.shape_encoding_policy = "zeromat_shape";
                            peeled_star_joins[i]->phys_plan.distribution_policy =
                                "zeromat_dim_bounded";
                            peeled_star_joins[i]->phys_plan.unified_cost_selected_ms =
                                peeled_eval.cost_fused_ms;
                            peeled_star_joins[i]->phys_plan.unified_cost_alt_ms =
                                peeled_eval.cost_mat_agg_ms;
                            peeled_star_joins[i]->phys_plan.unified_cost_alt_strategy =
                                peeled_eval.mat_strategy_label;
                        }
                    }
                    if (node.phys_plan.data_feature_trust ==
                            DataFeatureTrust::UnverifiedEstimate &&
                        !peeled_star_joins.empty() && peeled_star_joins[0] != nullptr) {
                        node.phys_plan.data_feature_trust =
                            peeled_star_joins[0]->phys_plan.data_feature_trust;
                    }
                }
            }
            if (upside_down || !cost_approved) {
                ClearStarZeroMatSpineRecursive(node, node.opt_pipeline_stage_id, 0);
                if (peeled_eval.is_star_candidate) {
                    node.phys_plan.distribution_policy = "zeromat_rejected_high_ndv";
                    node.phys_plan.unified_cost_selected_ms = peeled_eval.cost_mat_agg_ms;
                    node.phys_plan.unified_cost_alt_ms = peeled_eval.cost_fused_ms;
                    node.phys_plan.unified_cost_alt_strategy = "fused_zeromat_star";
                }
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

    if (node.kind == ExecNodeKind::AGGREGATE &&
        node.phys_plan.agg_dispatch == AggDispatchKind::StandardAgg &&
        (node.phys_plan.aot_template == AotTemplateId::AggTinyAlu ||
         node.phys_plan.expr_tier == ExprExecTier::E5WholeStageJit)) {
        node.phys_plan.agg_dispatch = AggDispatchKind::FusedExprAgg;
    }
    node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
    if (node.opt_prefer_zeromat_star) {
        node.phys_plan.aot_gate_class = AotGateClass::DataFeatureDependent;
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

void RunSelector3AggStrategyAndAqe(ClientContext *client_ctx,
                                   int32_t device_id,
                                   ExecNode &root,
                                   const GpuHardwareCostProfile &hw,
                                   ExecutionTier tier,
                                   const std::string &forced_variant,
                                   const DagCtePlanSummary &dag_summary,
                                   PhysicalPlanSelectionReport &report) {
    const uint64_t vram_budget =
        EffectiveQueryVramBudgetBytes(hw, report.effective_vram_budget_bytes);
    RunSelector3Recursive(client_ctx, device_id, root, hw, tier, forced_variant, dag_summary,
                          vram_budget, report, 0);
}

void RunSelector5FusionBoundary(ExecNode &root,
                                const GpuHardwareCostProfile &hw,
                                ExecutionTier tier,
                                const std::string &forced_variant,
                                const DagCtePlanSummary &dag_summary,
                                bool dict_propagation_disabled,
                                PhysicalPlanSelectionReport &report) {
    const bool tier1_base = (tier == ExecutionTier::Tier1Base);
    std::unordered_set<const ExecNode *> selector3_approved_star;
    if (!tier1_base && forced_variant.empty()) {
        CollectApprovedStarAggNodesRec(root, selector3_approved_star, 0);
    }
    GpuFusionBoundaryStats fb_stats;
    RunGpuFusionBoundaryPlanner(root, hw, dag_summary, tier, forced_variant, &fb_stats);
    report.pipeline_stages_sliced = fb_stats.pipeline_stages_sliced;
    report.dict_demand_nodes_annotated =
        (tier1_base || dict_propagation_disabled) ? 0u : fb_stats.dict_demand_nodes_annotated;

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
