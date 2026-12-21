// SPDX-License-Identifier: Apache-2.0
// Rollup Aggregate Subsumption Pass (Pass 2.5):
// Reuses finer cached GROUP BY aggregate producers to serve coarser GROUP BY and ungrouped
// global aggregate consumers over identical row domains (identical base scan + canonical filters
// or bind-equivalent child subtrees) without rescanning base tables.
// Strict -std=c++11.
#pragma once

#include "executor/dag_cte_cache.hpp"

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/planner/expression.hpp"

#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

struct ExecNode;

// Per-AGGREGATE canonical profile shared between Pass 2 (same-group superset subsumption)
// and Pass 2.5 (coarser-group rollup subsumption).
struct AggSubsumptionProfile {
    const ExecNode *agg_node;
    bool valid;
    bool is_base_scan_mode;
    std::string domain_key;
    std::string domain_and_groups_key;
    std::vector<std::string> group_sigs;
    std::vector<unique_ptr<Expression>> canon_groups;
    std::vector<std::string> agg_sigs;
    std::vector<unique_ptr<Expression>> canon_aggs;

    AggSubsumptionProfile() : agg_node(nullptr), valid(false), is_base_scan_mode(false) {}
};

// Bind-info equivalence helpers exposed from dag_cse.cpp.
bool DagCseVerifyExprBindInfoEquivalent(const Expression &a, const Expression &b, int depth = 0);
bool DagCseVerifyNodeSubtreeExactBindInfo(const ExecNode &a, const ExecNode &b, int depth = 0);

// Pass 2.5: Finds coarser unbound AGGREGATE consumers that can be rolled up cleanly from a
// finer cached AGGREGATE producer (including already-bound Pass-2 superset producers).
void RunDagCseRollupSubsumptionPass(const std::vector<AggSubsumptionProfile> &agg_profiles,
                                    DagCtePlanSummary &summary,
                                    std::unordered_set<const ExecNode *> &bound_nodes,
                                    std::unordered_set<const ExecNode *> &dead_nodes);

} // namespace tenzza
} // namespace duckdb
