#pragma once

#include "duckdb.hpp"
#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {
namespace tqex {

class TqexPlanGenerator {
public:
	static string CreatePlanJson(const LogicalOperator &root);
	static string ExportExpression(const Expression &expr);
};

} // namespace tqex
} // namespace duckdb
