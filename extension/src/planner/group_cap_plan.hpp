// SPDX-License-Identifier: Apache-2.0
// Pure-AST plan analysis and synthetic IR builders for universal bounded
// group-creation cap (`GroupCap`) on unordered LIMIT over DISTINCT / AGGREGATE.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12); ZERO SC-07 tokens.
#pragma once

#include "plan/exec_ir.hpp"

#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

struct GroupCapPlan {
    static const uint64_t kMaxGroupCap = 4096ULL;

    const ExecNode *target;
    std::vector<const ExecNode *> peeled_projs;
    uint64_t limit_val;
    uint64_t offset_val;
    uint64_t cap;
    bool is_distinct;
    bool zero_agg_mode;
    bool has_mixed_fixed_varchar_keys;

    GroupCapPlan()
        : target(nullptr),
          limit_val(0ULL),
          offset_val(0ULL),
          cap(0ULL),
          is_distinct(false),
          zero_agg_mode(false),
          has_mixed_fixed_varchar_keys(false) {}
};

// Validates whether an unordered LIMIT over DISTINCT or grouped AGGREGATE
// (with zero or more strictly 1-to-1 non-throwing PROJECTION nodes between
// LIMIT and target) is eligible for bounded group-creation cap execution.
bool AnalyzeGroupCapLimitPlan(const ExecNode &limit_node, GroupCapPlan &out);

// Synthesizes a key-only AGGREGATE node (zero aggregates) to deduplicate
// group keys on a raw input window/morsel (`from_seed_keys == false`) or to
// merge already-extracted seed key tables (`from_seed_keys == true`).
ExecNode BuildGroupCapSeedDistinctNode(const ExecNode &target,
                                       bool from_seed_keys = false);

// Synthesizes a null-safe SEMI COMPARISON_JOIN (`IS NOT DISTINCT FROM` on all
// group keys, or fixed-width scalar keys only when `fixed_keys_only == true`)
// probing `probe_child` (left) against `seed_node` (right) while preserving all
// probe columns via full `left_projection_map`.
ExecNode BuildGroupCapSemiJoinNode(const ExecNode &target,
                                   const ExecNode &probe_child,
                                   const ExecNode &seed_node,
                                   bool fixed_keys_only = false);

// Pure-AST check: returns true if any expression in a linear scan/filter/proj
// chain below a zero-agg target may throw at runtime (disabling early stop).
bool GroupCapLinearChainMayThrow(const ExecNode &leaf,
                                 const std::vector<const ExecNode *> &ops);

} // namespace tenzza
} // namespace duckdb
