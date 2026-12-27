// SPDX-License-Identifier: Apache-2.0
// Cost & VRAM budget formulas built atop GpuHardwareCostProfile
// (`planner/gpu_cost_model.hpp` — zero ODR duplication, legal optimizer -> planner edge).
// Strict -std=c++11; ZERO executor/ includes.
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/gpu_cost_model.hpp"

#include "common/duckdb_type_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace duckdb {
namespace tenzza {

namespace cost_detail {

inline uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (a > max_u64 / b) {
        return max_u64;
    }
    return a * b;
}

inline uint64_t ScaleBytesU64(uint64_t base_bytes, double factor) {
    if (base_bytes == 0ULL || !std::isfinite(factor) || factor <= 0.0) {
        return 0ULL;
    }
    const double scaled = static_cast<double>(base_bytes) * factor;
    if (!std::isfinite(scaled) ||
        scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(scaled);
}

inline uint32_t EstimateExprReturnBytes(const Expression *expr, uint32_t default_varchar_bytes) {
    if (expr == nullptr) {
        return 8u;
    }
    const size_t scalar_w = DuckDbScalarByteWidth(expr->return_type);
    if (scalar_w > 0u) {
        return static_cast<uint32_t>(scalar_w);
    }
    if (expr->return_type.id() == LogicalTypeId::VARCHAR ||
        expr->return_type.id() == LogicalTypeId::BLOB) {
        return default_varchar_bytes + 16u;
    }
    return 16u;
}

} // namespace cost_detail

inline bool IsExecNodePipelineBreaker(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
    case ExecNodeKind::DISTINCT:
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
    case ExecNodeKind::WINDOW:
    case ExecNodeKind::MATERIALIZED_CTE:
    case ExecNodeKind::SET_OP:
        return true;
    default:
        return false;
    }
}

// Computes the effective per-query GPU VRAM budget in bytes: honors a live
// arbitrator-supplied budget (or TENZZA_VRAM_BUDGET_MB) clamped to device total VRAM,
// otherwise 80% of device total VRAM.
inline uint64_t EffectiveQueryVramBudgetBytes(const GpuHardwareCostProfile &hw,
                                              uint64_t arbitrator_budget_or_zero) {
    const uint64_t total_vram =
        (hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (8ULL << 30);
    if (arbitrator_budget_or_zero > 0ULL) {
        return (hw.total_vram_bytes > 0ULL)
                   ? std::min<uint64_t>(hw.total_vram_bytes, arbitrator_budget_or_zero)
                   : arbitrator_budget_or_zero;
    }
    const uint64_t default_budget = cost_detail::ScaleBytesU64(total_vram, 0.80);
    if (const char *raw = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
        if (raw[0] != '\0' && raw[0] != '-') {
            char *ep = nullptr;
            const unsigned long long mb = std::strtoull(raw, &ep, 10);
            if (ep != nullptr && ep != raw && mb > 0ULL &&
                mb <= (std::numeric_limits<uint64_t>::max() >> 20)) {
                const uint64_t env_bytes = static_cast<uint64_t>(mb) * (1ULL << 20);
                return std::min<uint64_t>(default_budget, env_bytes);
            }
        }
    }
    return default_budget;
}

// Estimates working-set VRAM bytes required by a pipeline breaker or operator node
// using propagated node/column statistics.
inline uint64_t EstimateBreakerVramBytes(const ExecNode &node, const EstimatedNodeStats &st) {
    const uint64_t rows = st.est_rows;
    const uint32_t row_bytes = (st.est_row_bytes >= 8u) ? st.est_row_bytes : 16u;

    switch (node.kind) {
    case ExecNodeKind::AGGREGATE: {
        if (node.groups.empty()) {
            const uint64_t num_aggs =
                std::max<uint64_t>(1ULL, static_cast<uint64_t>(node.expressions.size()));
            return std::max<uint64_t>(4096ULL, num_aggs * 64ULL);
        }
        uint32_t key_bytes = 0u;
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            key_bytes += cost_detail::EstimateExprReturnBytes(node.groups[g].get(), 16u);
        }
        if (key_bytes < 8u) {
            key_bytes = 8u;
        }
        uint32_t agg_state_bytes = 0u;
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            uint32_t slot_w = 16u;
            if (a < node.extended_agg_specs.size() &&
                (node.extended_agg_specs[a].is_extended_op ||
                 node.extended_agg_specs[a].is_distinct ||
                 node.extended_agg_specs[a].is_quantile)) {
                slot_w = 32u;
            }
            agg_state_bytes += slot_w;
        }
        if (agg_state_bytes < 8u) {
            agg_state_bytes = 8u;
        }
        const uint64_t groups =
            std::max<uint64_t>(1ULL, (st.est_ndv > 0ULL) ? st.est_ndv : rows);
        if (node.has_grouping_sets && node.grouping_sets.size() > 1u) {
            // Grouping sets execute sequentially per set: estimate each set's NDV separately
            // (capped by prod(col_ndv) and input rows) and compute sequential peak VRAM as
            // total materialized output across sets plus the single largest set's HT overhead
            // (never double-multiplying already-summed st.est_ndv by grouping_sets.size()).
            uint64_t in_rows = rows;
            if (!node.children.empty() && node.children[0] &&
                node.children[0]->est_stats.populated && node.children[0]->est_stats.est_rows > 0ULL) {
                in_rows = node.children[0]->est_stats.est_rows;
            }
            const uint64_t row_cap = std::max<uint64_t>(1ULL, (in_rows > 0ULL) ? in_rows : groups);
            const uint64_t out_row_w = static_cast<uint64_t>(key_bytes + agg_state_bytes);
            bool any_col_stat = false;
            for (size_t g = 0u; g < node.groups.size() && g < st.col_stats.size(); ++g) {
                if (st.col_stats[g].has_stats || st.col_stats[g].distinct_count > 0ULL) {
                    any_col_stat = true;
                    break;
                }
            }
            if (any_col_stat) {
                const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
                uint64_t sum_out_bytes = 0ULL;
                uint64_t peak_set_extra = 0ULL;
                uint64_t peak_set_ht = 0ULL;
                for (size_t s = 0u; s < node.grouping_sets.size(); ++s) {
                    const GroupingSet &gset = node.grouping_sets[s];
                    uint64_t set_groups = 1ULL;
                    uint32_t set_key_bytes = 0u;
                    if (!gset.empty()) {
                        uint64_t prod_ndv = 1ULL;
                        for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
                            const idx_t gi = *it;
                            if (gi < node.groups.size()) {
                                set_key_bytes += cost_detail::EstimateExprReturnBytes(
                                    node.groups[gi].get(), 16u);
                            }
                            uint64_t c_ndv = row_cap;
                            if (gi < st.col_stats.size() && st.col_stats[gi].distinct_count > 0ULL) {
                                c_ndv = st.col_stats[gi].distinct_count;
                            }
                            prod_ndv = cost_detail::SaturatingMulU64(prod_ndv, c_ndv);
                        }
                        set_groups = std::max<uint64_t>(1ULL, std::min<uint64_t>(row_cap, prod_ndv));
                    }
                    if (set_key_bytes < 8u) {
                        set_key_bytes = 8u;
                    }
                    const uint64_t set_out = cost_detail::SaturatingMulU64(set_groups, out_row_w);
                    const uint64_t set_raw = cost_detail::SaturatingMulU64(
                        set_groups, static_cast<uint64_t>(set_key_bytes + agg_state_bytes));
                    const uint64_t set_ht = cost_detail::ScaleBytesU64(set_raw, 2.2);
                    const uint64_t set_extra = (set_ht > set_out) ? (set_ht - set_out) : 0ULL;
                    if (sum_out_bytes > max_u64 - set_out) {
                        sum_out_bytes = max_u64;
                    } else {
                        sum_out_bytes += set_out;
                    }
                    peak_set_extra = std::max<uint64_t>(peak_set_extra, set_extra);
                    peak_set_ht = std::max<uint64_t>(peak_set_ht, set_ht);
                }
                const uint64_t seq_peak =
                    (sum_out_bytes > max_u64 - peak_set_extra) ? max_u64
                                                               : (sum_out_bytes + peak_set_extra);
                return std::max<uint64_t>(peak_set_ht, seq_peak);
            }
            const uint64_t raw_bytes = cost_detail::SaturatingMulU64(groups, out_row_w);
            return cost_detail::ScaleBytesU64(raw_bytes, 2.2);
        }
        const uint64_t raw_bytes =
            cost_detail::SaturatingMulU64(groups, static_cast<uint64_t>(key_bytes + agg_state_bytes));
        return cost_detail::ScaleBytesU64(raw_bytes, 2.2);
    }

    case ExecNodeKind::DISTINCT: {
        const uint64_t groups =
            std::max<uint64_t>(1ULL, (st.est_ndv > 0ULL) ? st.est_ndv : rows);
        const uint64_t raw_bytes =
            cost_detail::SaturatingMulU64(groups, static_cast<uint64_t>(row_bytes) + 8ULL);
        return cost_detail::ScaleBytesU64(raw_bytes, 2.2);
    }

    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
    case ExecNodeKind::CROSS_PRODUCT: {
        uint64_t build_rows = rows;
        uint32_t payload_bytes = row_bytes;
        if (node.children.size() >= 2u) {
            const size_t build_idx = node.phys_plan.swap_join_sides ? 0u : 1u;
            if (node.children[build_idx]) {
                const ExecNode &build_child = *node.children[build_idx];
                if (build_child.est_stats.populated) {
                    build_rows = build_child.est_stats.est_rows;
                    payload_bytes = (build_child.est_stats.est_row_bytes >= 8u)
                                        ? build_child.est_stats.est_row_bytes
                                        : row_bytes;
                } else if (build_child.has_estimated_cardinality) {
                    build_rows = build_child.estimated_cardinality;
                }
            }
        }
        uint32_t key_bytes = 0u;
        for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
            key_bytes += cost_detail::EstimateExprReturnBytes(
                node.join_conditions[i].right.get(), 16u);
        }
        if (key_bytes < 8u) {
            key_bytes = 8u;
        }
        const uint64_t entry_bytes =
            static_cast<uint64_t>(key_bytes) + static_cast<uint64_t>(payload_bytes) + 16ULL;
        const uint64_t raw_bytes = cost_detail::SaturatingMulU64(build_rows, entry_bytes);
        return cost_detail::ScaleBytesU64(raw_bytes, 2.2);
    }

    case ExecNodeKind::TOP_N: {
        uint64_t limit_k = rows;
        if (node.has_limit && node.limit_val >= 0) {
            const uint64_t off =
                (node.offset_val > 0) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
            limit_k = static_cast<uint64_t>(node.limit_val) + off;
            if (rows > 0ULL && rows < limit_k) {
                limit_k = rows;
            }
        }
        const uint64_t raw_bytes =
            cost_detail::SaturatingMulU64(limit_k, static_cast<uint64_t>(row_bytes));
        return std::max<uint64_t>(4096ULL, cost_detail::SaturatingMulU64(raw_bytes, 4ULL));
    }

    case ExecNodeKind::ORDER_BY: {
        uint32_t key_bytes = 0u;
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            key_bytes += cost_detail::EstimateExprReturnBytes(node.orders[i].expression.get(), 16u);
        }
        if (key_bytes < 8u) {
            key_bytes = 8u;
        }
        const uint64_t raw_bytes =
            cost_detail::SaturatingMulU64(rows, static_cast<uint64_t>(key_bytes) + 8ULL);
        return cost_detail::ScaleBytesU64(raw_bytes, 2.5);
    }

    case ExecNodeKind::WINDOW: {
        const uint64_t raw_bytes =
            cost_detail::SaturatingMulU64(rows, static_cast<uint64_t>(row_bytes) + 24ULL);
        return cost_detail::ScaleBytesU64(raw_bytes, 2.0);
    }

    case ExecNodeKind::MATERIALIZED_CTE: {
        const uint64_t raw_bytes =
            cost_detail::SaturatingMulU64(rows, static_cast<uint64_t>(row_bytes));
        return cost_detail::ScaleBytesU64(raw_bytes, 1.25);
    }

    case ExecNodeKind::SET_OP: {
        const uint64_t entry_bytes =
            static_cast<uint64_t>(row_bytes) + (node.setop_all ? 0ULL : 16ULL);
        const uint64_t raw_bytes = cost_detail::SaturatingMulU64(rows, entry_bytes);
        return cost_detail::ScaleBytesU64(raw_bytes, node.setop_all ? 1.5 : 2.2);
    }

    default:
        return cost_detail::SaturatingMulU64(rows, static_cast<uint64_t>(row_bytes));
    }
}

// Estimates GPU expression evaluation latency in microseconds across expression tiers
// (AotCompiled vs E5WholeStageJit vs E3BytecodeVM), driven strictly by live hardware profile.
inline double EstimateExprTierCostUs(const GpuHardwareCostProfile &hw,
                                     ExprExecTier tier,
                                     uint64_t rows,
                                     uint32_t instrs,
                                     bool cache_hit) {
    const double bw_gbps = (hw.est_hbm_bw_gbps > 1.0) ? hw.est_hbm_bw_gbps : 500.0;
    const double bytes_per_us = bw_gbps * 1000.0; // 1 GB/s == 1000 B/us
    const double sms = (hw.sm_count > 0u) ? static_cast<double>(hw.sm_count) : 32.0;
    const double eff_instrs = static_cast<double>((instrs > 0u) ? instrs : 1u);
    const double r = static_cast<double>(rows);

    switch (tier) {
    case ExprExecTier::AotCompiled: {
        const double launch_us = 12.0;
        const double mem_us = (r * 16.0) / bytes_per_us;
        const double alu_us = (r * eff_instrs * 0.0004) / sms;
        return launch_us + mem_us + alu_us;
    }
    case ExprExecTier::E5WholeStageJit: {
        const double compile_or_lookup_us = cache_hit ? 25.0 : 15000.0;
        const double mem_us = (r * 18.0) / bytes_per_us;
        const double alu_us = (r * eff_instrs * 0.0006) / sms;
        return compile_or_lookup_us + mem_us + alu_us;
    }
    case ExprExecTier::E3BytecodeVM:
    default: {
        const double launch_us = 15.0;
        const double mem_us = (r * (24.0 + 4.0 * eff_instrs)) / bytes_per_us;
        const double vm_us = (r * eff_instrs * 0.0035) / sms;
        return launch_us + mem_us + vm_us;
    }
    }
}

} // namespace tenzza
} // namespace duckdb
