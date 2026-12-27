// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb.hpp"
#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {
namespace tenzza {

struct ExecNode;

class PlanJsonSerializer {
public:
	static string CreatePlanJson(const LogicalOperator &root);
	static string ExportExpression(const Expression &expr);
	static const ExecNode *SelectPrimaryExecNode(const ExecNode &exec_root);
	static string OverlayExecAttribution(const string &logical_plan_json, const ExecNode &exec_root);
};

} // namespace tenzza
} // namespace duckdb
