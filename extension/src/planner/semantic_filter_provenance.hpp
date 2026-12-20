// SPDX-License-Identifier: Apache-2.0
// Semantic filter provenance capture, survival verification, and optimizer-derived
// join-range preservation for DuckDB logical plans (strict C++11).
#pragma once

#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace tenzza {

using SemanticFilterCapture = TenzzaSemanticFilterCapture;

struct BaseColumnIdentity {
    idx_t table_index;
    idx_t physical_column_id;
    LogicalType type;
};

bool SameBaseColumn(const BaseColumnIdentity &left, const BaseColumnIdentity &right);

class BaseColumnResolver {
public:
    explicit BaseColumnResolver(LogicalOperator &plan);

    bool Resolve(const BoundColumnRefExpression &column, BaseColumnIdentity &result) const;
    static bool IsLosslessInternalCompressionFunction(const BoundFunctionExpression &fn);
    bool ResolveExpression(const Expression &expression, BaseColumnIdentity &result) const;

private:
    static uint64_t PackKey(const ColumnBinding &binding);
    void Add(ColumnBinding binding, BaseColumnIdentity identity);
    bool IsAmbiguous(const ColumnBinding &binding) const;
    void Collect(LogicalOperator &op);

    std::unordered_map<uint64_t, BaseColumnIdentity> bindings;
    std::unordered_set<uint64_t> ambiguous_bindings;
};

TenzzaSemanticFilterCapture CaptureSemanticFilters(ClientContext &context, LogicalOperator &plan);

bool VerifyIncompleteSemanticFiltersSurvive(ClientContext &context,
                                            unique_ptr<LogicalOperator> &plan,
                                            const TenzzaSemanticFilterCapture &capture);

void PreserveSemanticFilters(LogicalOperator &op, const TenzzaSemanticFilterCapture &capture);

void MarkOptimizerDerivedJoinRangeFilters(LogicalOperator &plan,
                                          const TenzzaSemanticFilterCapture &capture);

} // namespace tenzza
} // namespace duckdb
