// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb.hpp"
#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {
namespace tenzza {

class PlanJsonSerializer {
public:
	static string CreatePlanJson(const LogicalOperator &root);
	static string ExportExpression(const Expression &expr);
};

} // namespace tenzza
} // namespace duckdb
