// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "plan/exec_ir.hpp"
#include "duckdb/main/client_config.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#ifdef TENZZA_PACKED_VARCHAR_130
#include "duckdb/execution/operator/join/physical_nested_loop_join.hpp"
#endif

namespace duckdb {
namespace tenzza {

// Mirror the reference physical operator at the lowering boundary. In 1.3.0
// PhysicalComparisonJoin puts partition expressions first. PhysicalAsOfJoin
// builds its null-sensitive list from lhs_orders.size(), which is zero until
// the sole range key is appended. Consequently it rejects a NULL in the first
// probe key and compares subsequent partition keys with grouping equality.
// The nested-loop and IEJoin implementations have separate comparison rules.
inline void BindAsofPartitionNulls(ClientContext &context, const LogicalComparisonJoin &join,
                                    vector<ExecJoinCondSpec> &conditions) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (conditions.size() < 2u) return;
    const auto &config = ClientConfig::GetConfig(context);
    if (config.force_asof_iejoin) return;
    const auto &probe = *join.children[0];
    if (!join.predicate && (join.join_type == JoinType::INNER || join.join_type == JoinType::LEFT) &&
        probe.has_estimated_cardinality && probe.estimated_cardinality <= config.asof_loop_join_threshold &&
        PhysicalNestedLoopJoin::IsSupported(join.conditions, join.join_type)) return;
    bool first = true;
    for (auto &condition : conditions) {
        if (condition.comparison != ExpressionType::COMPARE_EQUAL &&
            condition.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) continue;
        condition.comparison = first ? ExpressionType::COMPARE_EQUAL : ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        first = false;
    }
#else
    (void)context;
    (void)join;
    (void)conditions;
#endif
}

} // namespace tenzza
} // namespace duckdb
