// SPDX-License-Identifier: Apache-2.0
// Post-GPU Physical Rule 1: `DagCteAndRollupShare`
// Analyzes an ExecNode tree for duplicate subtrees, aggregate subsumption, and
// rollup aggregate sharing via `AnalyzeExecTreeForDagCte`, stamping `opt_dag_cte_key`
// and `phys_plan.dag_cte_key`.
// Strict -std=c++11; ZERO executor/ includes.

#include "optimizer/physical/physical_pass_manager.hpp"

#include "plan/exec_ir.hpp"

#include <cstdint>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxDagWalkDepth = 128;

uint32_t StampDagBindingsRecursive(ExecNode &node,
                                   const DagCtePlanSummary &summary,
                                   int depth) {
    if (depth > kMaxDagWalkDepth) {
        return 0u;
    }
    uint32_t stamped = 0u;
    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator it =
        summary.bindings.find(&node);
    if (it != summary.bindings.end() && it->second.group_key != 0ULL) {
        node.opt_dag_cte_key = it->second.group_key;
        node.phys_plan.dag_cte_key = it->second.group_key;
        if (it->second.is_rollup_consumer && node.kind == ExecNodeKind::AGGREGATE) {
            node.phys_plan.agg_strategy = AggStrategy::RollupFromCachedProducer;
        } else if (node.phys_plan.agg_strategy == AggStrategy::RollupFromCachedProducer) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        }
        ++stamped;
    } else {
        node.opt_dag_cte_key = 0ULL;
        node.phys_plan.dag_cte_key = 0ULL;
        if (node.phys_plan.agg_strategy == AggStrategy::RollupFromCachedProducer) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        }
    }

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            stamped += StampDagBindingsRecursive(*node.children[c], summary, depth + 1);
        }
    }
    return stamped;
}

class DagCteAndRollupShareRule : public IPhysicalRule {
public:
    const char *Name() const override {
        return "DagCteAndRollupShare";
    }

    bool Apply(ExecNode &root, PhysicalOptContext &ctx) override {
        const DagCtePlanSummary summary = AnalyzeExecTreeForDagCte(root);
        if (ctx.dag_summary_out != nullptr) {
            *ctx.dag_summary_out = summary;
        }
        const uint32_t stamped = StampDagBindingsRecursive(root, summary, 0);
        return stamped > 0u || !summary.bindings.empty();
    }
};

} // namespace

unique_ptr<IPhysicalRule> MakeDagCteAndRollupShareRule() {
    return unique_ptr<IPhysicalRule>(new DagCteAndRollupShareRule());
}

} // namespace tenzza
} // namespace duckdb
