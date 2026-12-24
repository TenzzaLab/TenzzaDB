// SPDX-License-Identifier: Apache-2.0
// Per-family DuckDB LogicalOperator -> pure `plan/exec_ir.hpp` ExecNode translators
// (Strangler Fig adapter delegating cleanly to `LowerLogicalPlanToExecTree` after
// pure `gpu_admission` verification).
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/admission/gpu_admission.hpp"

#include "duckdb/planner/logical_operator.hpp"

#include <cstdint>
#include <string>

namespace duckdb {

class ClientContext;

namespace tenzza {

enum class OperatorTranslatorFamily : uint8_t {
    SCAN = 0,
    FILTER_PROJ = 1,
    AGG = 2,
    JOIN = 3,
    WINDOW_SORT_LIMIT_SETOP_CTE = 4,
    UNSUPPORTED = 5,
};

struct OperatorTranslationResult {
    bool ok;
    OperatorTranslatorFamily family;
    shared_ptr<ExecNode> node;
    std::string error;

    OperatorTranslationResult()
        : ok(false), family(OperatorTranslatorFamily::UNSUPPORTED) {}
};

// Classifies a DuckDB LogicalOperator into one of the 5 modular translator families.
OperatorTranslatorFamily ClassifyTranslatorFamily(const LogicalOperator &op);

// Per-family translator entrypoints validating operator family + admission and emitting
// canonical `plan/exec_ir.hpp` `ExecNode` trees.
OperatorTranslationResult TranslateScanNode(ClientContext &context, const LogicalOperator &op);
OperatorTranslationResult TranslateFilterProjNode(ClientContext &context, const LogicalOperator &op);
OperatorTranslationResult TranslateAggNode(ClientContext &context, const LogicalOperator &op);
OperatorTranslationResult TranslateJoinNode(ClientContext &context, const LogicalOperator &op);
OperatorTranslationResult TranslateWindowSortLimitSetOpCteNode(ClientContext &context,
                                                               const LogicalOperator &op);

// End-to-end logical-to-ExecNode translator running pure `EvaluateWholeQueryAdmission`
// fail-closed before delegating to `LowerLogicalPlanToExecTree`.
shared_ptr<ExecNode> TranslateLogicalTreeToExecTree(ClientContext &context,
                                                    const LogicalOperator &root,
                                                    std::string &fail_reason);

} // namespace tenzza
} // namespace duckdb
