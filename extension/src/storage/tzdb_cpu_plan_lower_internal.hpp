// SPDX-License-Identifier: Apache-2.0
// Internal shared declarations between tzdb_cpu_plan_lower_expr.cpp and
// tzdb_cpu_plan_lower_plan.cpp (strict -std=c++11; zero GPU / NativePlan deps).
#pragma once

#include "storage/tzdb_cpu_plan.hpp"

#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace tzdb_cpu_lower_detail {
bool MapExprCmpToResOp(ExpressionType et, int32_t &op_out);

struct ProjectionChain {
    vector<const LogicalProjection *> projections;
    const LogicalGet *scan_get;

    ProjectionChain() : scan_get(nullptr) {}
};

const Expression *ResolveExprThroughProjections(const Expression &expr,
                                                const vector<const LogicalProjection *> &projs,
                                                bool strip_compression, int depth);

bool ResolveExprToScanSlot(const Expression &expr, const ProjectionChain &chain, idx_t &out_slot,
                           bool strip_compression = false);

unique_ptr<TzdbCpuScanSpec> BuildScanSpec(const LogicalGet &get);

bool LowerResidualFilterExpr(const Expression &expr, const ProjectionChain &chain,
                             TzdbCpuPlan &plan);

bool PeelFilterProjectionChainToGet(const LogicalOperator *node, ProjectionChain &chain,
                                    vector<const Expression *> &residual_filters);

bool TryMapAggregateKind(const string &raw_name, TzdbCpuAggKind &out_kind);

bool TryExtractTemporalGroupKey(const Expression &expr, const ProjectionChain &chain,
                                const TzdbCpuScanSpec &scan, TzdbCpuTemporalKeyExpr &out);

bool TryLowerStringCaseKey(const Expression &expr, const ProjectionChain &chain,
                           TzdbCpuPlan &plan, TzdbCpuGroupedKeySpec &out_key);

bool ResolveOrderDirection(ClientContext &context, const BoundOrderByNode &ord, bool &desc_out,
                           bool &nulls_first_out);

bool ExtractConstantLimitOffset(const LogicalLimit &lim, int64_t &limit_out, int64_t &offset_out);

unique_ptr<TzdbCpuPlan> TryLowerLinearAggregateScan(const LogicalOperator &root);

bool TryResolveRawSignedColumnSlot(const Expression &expr, const ProjectionChain &chain,
                                   const TzdbCpuScanSpec &scan, idx_t &out_slot);

bool TryResolveRawSignedAffineSumInput(const BoundAggregateExpression &aexpr,
                                       const ProjectionChain &chain, const TzdbCpuScanSpec &scan,
                                       idx_t &out_slot, int64_t &out_const);

} // namespace tzdb_cpu_lower_detail
} // namespace tenzza
} // namespace duckdb
