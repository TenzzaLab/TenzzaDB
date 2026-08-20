#pragma once

#include "duckdb.hpp"
#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {
namespace tqex {

class TqexPlanGenerator {
public:
	static string CreatePlanJson(const LogicalOperator &root);
	static string ExportExpression(const Expression &expr);

private:
	static string ExportOperator(const LogicalOperator &op);
	static string JsonString(const string &value);
	static string JsonEscape(const string &value);
};

} // namespace tqex
} // namespace duckdb
