// SPDX-License-Identifier: Apache-2.0
// Pure GPU admission boundary (`EvaluateWholeQueryAdmission`, `EvaluateOperatorAdmission`,
// `EvaluateMixedModeSubtreeAdmission`) backed strictly by `plan/gpu_capability_contract.hpp`,
// `plan/memory_bounded_policy.hpp`, and `common/duckdb_type_bridge.hpp`.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.
#pragma once

#include "common/duckdb_type_bridge.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "tenzza_support.hpp"

#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

struct GpuAdmissionOptions {
    bool reject_volatile;
    bool allow_masked_host_leaves;
    uint64_t live_headroom_bytes;

    GpuAdmissionOptions()
        : reject_volatile(true),
          allow_masked_host_leaves(true),
          live_headroom_bytes(plan::MemoryBoundedPolicy::kHeadroomUnknown) {}
};

struct GpuAdmissionDecision {
    bool admitted;
    plan::ExprGpuCapability capability;
    TenzzaSupportCode support_code;
    std::string reason;
    bool has_non_binary_collation;
    std::string non_binary_collation;
    bool requires_morsel_chunking;
    bool is_pure_leaf_or_unary_subtree;
    uint32_t inspected_operators;
    uint32_t inspected_expressions;

    GpuAdmissionDecision()
        : admitted(false),
          capability(plan::ExprGpuCapability::UNSUPPORTED),
          support_code(TenzzaSupportCode::NOT_EVALUATED),
          has_non_binary_collation(false),
          requires_morsel_chunking(false),
          is_pure_leaf_or_unary_subtree(false),
          inspected_operators(0u),
          inspected_expressions(0u) {}
};

// Recursively verifies that `type` (scalar or nested) contains zero non-binary VARCHAR collations.
bool ValidateBinaryVarcharTypeRecursive(const LogicalType &type, std::string &collation_out);

// Classifies a single DuckDB bound Expression against the GPU capability contract and
// binary VARCHAR collation requirement.
GpuAdmissionDecision EvaluateExpressionAdmission(
    const Expression &expr,
    const GpuAdmissionOptions &opts = GpuAdmissionOptions());

// Evaluates GPU admission for a single DuckDB LogicalOperator (operator kind, output types,
// collations, attached expressions, and memory-bounded chunking hints).
GpuAdmissionDecision EvaluateOperatorAdmission(
    const LogicalOperator &op,
    const GpuAdmissionOptions &opts = GpuAdmissionOptions());

// Evaluates whole-query GPU admission across an entire DuckDB LogicalOperator tree fail-closed.
GpuAdmissionDecision EvaluateWholeQueryAdmission(
    const LogicalOperator &root,
    const GpuAdmissionOptions &opts = GpuAdmissionOptions());

// Evaluates mixed-mode subtree admission (leaf scan or unary streaming subtree) fail-closed.
GpuAdmissionDecision EvaluateMixedModeSubtreeAdmission(
    const LogicalOperator &subtree_root,
    const GpuAdmissionOptions &opts = GpuAdmissionOptions());

} // namespace tenzza
} // namespace duckdb
