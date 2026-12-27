#include "plan/plan_json_serializer.hpp"

#include "plan/exec_ir.hpp"

#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

#include <type_traits>

namespace duckdb {
namespace tenzza {

namespace {
class JsonWriter;
void AppendExpression(JsonWriter &out, const Expression &expr, const string *alias = nullptr);
void AppendOperator(JsonWriter &out, const LogicalOperator &op);

// Fragments borrow values only for the enclosing insertion expression. They
// never retain a plan or create an intermediate serialized child string.
struct JsonStringFragment {
	explicit JsonStringFragment(const string &value_p) : value(value_p) {}
	const string &value;
};
struct ExpressionFragment {
	ExpressionFragment(const Expression &value_p, const string *alias_p = nullptr)
	    : value(value_p), alias(alias_p) {}
	const Expression &value;
	const string *alias;
};
struct OperatorFragment {
	explicit OperatorFragment(const LogicalOperator &value_p) : value(value_p) {}
	const LogicalOperator &value;
};
JsonStringFragment JsonString(const string &value) { return JsonStringFragment(value); }
ExpressionFragment ExportExpression(const Expression &value) { return ExpressionFragment(value); }
OperatorFragment ExportOperator(const LogicalOperator &value) { return OperatorFragment(value); }

class JsonWriter {
public:
	explicit JsonWriter(string &output_p) : output(output_p) {}
	JsonWriter &operator<<(const char *value) { output.append(value); return *this; }
	JsonWriter &operator<<(const string &value) { output.append(value); return *this; }
	template <class T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
	JsonWriter &operator<<(T value) {
		// Preserve the actual signed/unsigned carrier (including scan ROWID
		// sentinels). The extension target remains C++11; integer to_string
		// avoids iostream machinery without requiring C++17 charconv.
		output.append(std::to_string(value));
		return *this;
	}
	JsonWriter &operator<<(JsonStringFragment fragment) {
		output.push_back('"');
		for (auto ch : fragment.value) {
			switch (ch) {
			case '"': output.append("\\\""); break;
			case '\\': output.append("\\\\"); break;
			case '\b': output.append("\\b"); break;
			case '\f': output.append("\\f"); break;
			case '\n': output.append("\\n"); break;
			case '\r': output.append("\\r"); break;
			case '\t': output.append("\\t"); break;
			default:
				if (static_cast<unsigned char>(ch) < 0x20) {
					constexpr char hex[] = "0123456789abcdef";
					output.append("\\u00");
					output.push_back(hex[(ch >> 4) & 0x0f]);
					output.push_back(hex[ch & 0x0f]);
				} else {
					output.push_back(ch);
				}
			}
		}
		output.push_back('"');
		return *this;
	}
	JsonWriter &operator<<(ExpressionFragment fragment) {
		AppendExpression(*this, fragment.value, fragment.alias);
		return *this;
	}
	JsonWriter &operator<<(OperatorFragment fragment) {
		AppendOperator(*this, fragment.value);
		return *this;
	}
private:
	string &output;
};

static string TenzzaOperatorName(LogicalOperatorType type) {
	switch (type) {
	case LogicalOperatorType::LOGICAL_GET:
		return "TABLE_SCAN";
	case LogicalOperatorType::LOGICAL_FILTER:
		return "FILTER";
	case LogicalOperatorType::LOGICAL_PROJECTION:
		return "PROJECTION";
	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		return "HASH_GROUP_BY";
	case LogicalOperatorType::LOGICAL_ORDER_BY:
		return "ORDER_BY";
	case LogicalOperatorType::LOGICAL_TOP_N:
		return "TOP_N";
	case LogicalOperatorType::LOGICAL_LIMIT:
		return "LIMIT";
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN:
		return "JOIN";
	case LogicalOperatorType::LOGICAL_DELIM_GET:
		return "COLUMN_DATA_SCAN";
	default:
		return LogicalOperatorToString(type);
	}
}

static void ExportExpressionList(JsonWriter &out, const vector<unique_ptr<Expression>> &expressions) {
	out << "[";
	for (idx_t i = 0; i < expressions.size(); i++) {
		if (i > 0) {
			out << ",";
		}
		out << ExportExpression(*expressions[i]);
	}
	out << "]";
}

static string OrderTypeName(OrderType type) {
	switch (type) {
	case OrderType::ASCENDING:
		return "ASCENDING";
	case OrderType::DESCENDING:
		return "DESCENDING";
	case OrderType::ORDER_DEFAULT:
		return "ORDER_DEFAULT";
	default:
		return "INVALID";
	}
}

static string LimitNodeTypeName(LimitNodeType type) {
	switch (type) {
	case LimitNodeType::UNSET:
		return "UNSET";
	case LimitNodeType::CONSTANT_VALUE:
		return "CONSTANT_VALUE";
	case LimitNodeType::CONSTANT_PERCENTAGE:
		return "CONSTANT_PERCENTAGE";
	case LimitNodeType::EXPRESSION_VALUE:
		return "EXPRESSION_VALUE";
	case LimitNodeType::EXPRESSION_PERCENTAGE:
		return "EXPRESSION_PERCENTAGE";
	default:
		return "INVALID";
	}
}

static string TenzzaAggregateName(const string &name, bool has_children) {
	auto lower_name = StringUtil::Lower(name);
	if (lower_name == "count_star") {
		return "COUNT_STAR";
	}
	if (lower_name == "count" && !has_children) {
		return "COUNT_STAR";
	}
	if (lower_name == "count") {
		return "COUNT_COL";
	}
	if (lower_name == "sum") {
		return "SUM";
	}
	if (lower_name == "avg") {
		return "AVG";
	}
	if (lower_name == "min") {
		return "MIN";
	}
	if (lower_name == "max") {
		return "MAX";
	}
	return name;
}

static string TenzzaFunctionName(const string &name) {
	if (name == "+") {
		return "add";
	}
	if (name == "-") {
		return "subtract";
	}
	if (name == "*") {
		return "multiply";
	}
	if (name == "/") {
		return "divide";
	}
	if (name == "%") {
		return "modulo";
	}
	return name;
}

static string TenzzaComparisonName(ExpressionType type) {
	switch (type) {
	case ExpressionType::COMPARE_EQUAL:
		return "eq";
	case ExpressionType::COMPARE_NOTEQUAL:
		return "ne";
	case ExpressionType::COMPARE_LESSTHAN:
		return "lt";
	case ExpressionType::COMPARE_LESSTHANOREQUALTO:
		return "le";
	case ExpressionType::COMPARE_GREATERTHAN:
		return "gt";
	case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
		return "ge";
	default:
		return ExpressionTypeToString(type);
	}
}

static string TenzzaLogicName(ExpressionType type) {
	switch (type) {
	case ExpressionType::CONJUNCTION_AND:
		return "and";
	case ExpressionType::CONJUNCTION_OR:
		return "or";
	default:
		return ExpressionTypeToString(type);
	}
}

static string TenzzaOperatorFunctionName(ExpressionType type) {
	auto type_name = ExpressionTypeToString(type);
	if (type_name == "IN" || type_name == "COMPARE_IN") {
		return "in";
	}
	return type_name;
}

static void ExportOrders(JsonWriter &out, const vector<BoundOrderByNode> &orders) {
	out << "[";
	for (idx_t i = 0; i < orders.size(); i++) {
		if (i > 0) {
			out << ",";
		}
		out << "{";
		out << "\"expr\":" << ExportExpression(*orders[i].expression);
		out << ",\"desc\":" << (orders[i].type == OrderType::DESCENDING ? "true" : "false");
		out << "}";
	}
	out << "]";
}

static void ExportLimitValue(JsonWriter &out, const BoundLimitNode &node, const char *default_value) {
	if (node.Type() == LimitNodeType::CONSTANT_VALUE) {
		out << node.GetConstantValue();
	} else {
		out << default_value;
	}
}

void AppendExpression(JsonWriter &out, const Expression &expr, const string *alias) {
	out << "{";

	switch (expr.expression_class) {
	case ExpressionClass::BOUND_REF: {
		auto &bound = expr.Cast<BoundReferenceExpression>();
		out << "\"col\":" << bound.index;
		break;
	}
	case ExpressionClass::BOUND_CONSTANT: {
		auto &constant = expr.Cast<BoundConstantExpression>();
		out << "\"const\":" << JsonString(constant.value.ToSQLString());
		break;
	}
	case ExpressionClass::BOUND_COMPARISON: {
		auto &comparison = expr.Cast<BoundComparisonExpression>();
		out << "\"fn\":" << JsonString(TenzzaComparisonName(comparison.GetExpressionType()));
		out << ",\"args\":[" << ExportExpression(*comparison.left) << "," << ExportExpression(*comparison.right) << "]";
		break;
	}
	case ExpressionClass::BOUND_CONJUNCTION: {
		auto &conjunction = expr.Cast<BoundConjunctionExpression>();
		out << "\"fn\":" << JsonString(TenzzaLogicName(conjunction.GetExpressionType()));
		out << ",\"args\":";
		ExportExpressionList(out, conjunction.children);
		break;
	}
	case ExpressionClass::BOUND_FUNCTION: {
		auto &function = expr.Cast<BoundFunctionExpression>();
		out << "\"fn\":" << JsonString(TenzzaFunctionName(function.function.name));
		out << ",\"args\":";
		ExportExpressionList(out, function.children);
		break;
	}
	case ExpressionClass::BOUND_CAST: {
		auto &cast = expr.Cast<BoundCastExpression>();
		out << "\"cast\":" << ExportExpression(*cast.child);
		break;
	}
	case ExpressionClass::BOUND_AGGREGATE: {
		auto &aggregate = expr.Cast<BoundAggregateExpression>();
		out << "\"agg\":" << JsonString(TenzzaAggregateName(aggregate.function.name, !aggregate.children.empty()));
		out << ",\"distinct\":" << (aggregate.IsDistinct() ? "true" : "false");
		out << ",\"args\":";
		ExportExpressionList(out, aggregate.children);
		if (aggregate.filter) {
			out << ",\"filter\":" << ExportExpression(*aggregate.filter);
		}
		break;
	}
	case ExpressionClass::BOUND_CASE: {
		auto &case_expr = expr.Cast<BoundCaseExpression>();
		out << "\"case\":[";
		for (idx_t i = 0; i < case_expr.case_checks.size(); i++) {
			if (i > 0) {
				out << ",";
			}
			auto &check = case_expr.case_checks[i];
			out << "{";
			out << "\"when\":" << ExportExpression(*check.when_expr);
			out << ",\"then\":" << ExportExpression(*check.then_expr);
			out << "}";
		}
		out << "]";
		if (case_expr.else_expr) {
			out << ",\"else\":" << ExportExpression(*case_expr.else_expr);
		}
		break;
	}
	case ExpressionClass::BOUND_OPERATOR: {
		auto &op_expr = expr.Cast<BoundOperatorExpression>();
		out << "\"fn\":" << JsonString(TenzzaOperatorFunctionName(op_expr.GetExpressionType()));
		out << ",\"args\":";
		ExportExpressionList(out, op_expr.children);
		break;
	}
	default:
		out << "\"unsupported\":" << JsonString(ExpressionClassToString(expr.expression_class));
		break;
	}

	if (alias) {
		out << ",\"alias\":" << JsonString(*alias);
	} else if (!expr.alias.empty()) {
		out << ",\"alias\":" << JsonString(expr.alias);
	} else {
		out << ",\"alias\":" << JsonString(expr.ToString());
	}
	out << "}";
}

static const char *DefaultLogicalDispatchName(LogicalOperatorType type) {
	switch (type) {
	case LogicalOperatorType::LOGICAL_GET:
		return ToString(ScanDispatchKind::StandardScan);
	case LogicalOperatorType::LOGICAL_LIMIT:
		return ToString(ScanDispatchKind::EarlyStopLimit);
	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		return ToString(AggDispatchKind::StandardAgg);
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN:
	case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		return ToString(JoinDispatchKind::StandardHashJoin);
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		return ToString(JoinDispatchKind::DelimJoin);
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
		return ToString(JoinDispatchKind::AsofJoin);
	case LogicalOperatorType::LOGICAL_WINDOW:
		return ToString(WindowDispatchKind::StandardWindow);
	case LogicalOperatorType::LOGICAL_ORDER_BY:
		return ToString(SortTopNDispatchKind::StandardSort);
	case LogicalOperatorType::LOGICAL_TOP_N:
		return ToString(SortTopNDispatchKind::RadixTopK);
	case LogicalOperatorType::LOGICAL_DISTINCT:
		return ToString(DistinctDispatchKind::StandardDistinct);
	case LogicalOperatorType::LOGICAL_UNION:
	case LogicalOperatorType::LOGICAL_EXCEPT:
	case LogicalOperatorType::LOGICAL_INTERSECT:
		return ToString(SetOpDispatchKind::StandardSetOp);
	default:
		return "Standard";
	}
}

static const char *ExecNodeKindJsonName(ExecNodeKind kind) {
	switch (kind) {
	case ExecNodeKind::SEQ_SCAN: return "SEQ_SCAN";
	case ExecNodeKind::DIRECT_STORAGE_SCAN: return "DIRECT_STORAGE_SCAN";
	case ExecNodeKind::CHUNK_GET: return "CHUNK_GET";
	case ExecNodeKind::DUMMY_SCAN: return "DUMMY_SCAN";
	case ExecNodeKind::EMPTY_RESULT: return "EMPTY_RESULT";
	case ExecNodeKind::FILTER: return "FILTER";
	case ExecNodeKind::PROJECTION: return "PROJECTION";
	case ExecNodeKind::AGGREGATE: return "AGGREGATE";
	case ExecNodeKind::COMPARISON_JOIN: return "COMPARISON_JOIN";
	case ExecNodeKind::ANY_JOIN: return "ANY_JOIN";
	case ExecNodeKind::CROSS_PRODUCT: return "CROSS_PRODUCT";
	case ExecNodeKind::DELIM_JOIN: return "DELIM_JOIN";
	case ExecNodeKind::DELIM_GET: return "DELIM_GET";
	case ExecNodeKind::MATERIALIZED_CTE: return "MATERIALIZED_CTE";
	case ExecNodeKind::CTE_REF: return "CTE_REF";
	case ExecNodeKind::ORDER_BY: return "ORDER_BY";
	case ExecNodeKind::TOP_N: return "TOP_N";
	case ExecNodeKind::LIMIT: return "LIMIT";
	case ExecNodeKind::DISTINCT: return "DISTINCT";
	case ExecNodeKind::WINDOW: return "WINDOW";
	case ExecNodeKind::SET_OP: return "SET_OP";
	case ExecNodeKind::EXPRESSION_GET: return "EXPRESSION_GET";
	case ExecNodeKind::ASOF_JOIN: return "ASOF_JOIN";
	}
	return "UNKNOWN";
}

void AppendExecNodeJson(JsonWriter &out, const ExecNode &node, int depth) {
	if (depth > 128) {
		out << "{}";
		return;
	}
	const PhysicalNodePlan &pp = node.phys_plan;
	const char *dispatch_val = ActiveDispatchName(node.kind, pp);
	const char *dispatch_key = ActiveDispatchFieldKey(node.kind);
	out << "{";
	out << "\"op\":" << JsonString(ExecNodeKindJsonName(node.kind));
	out << ",\"dispatch\":" << JsonString(dispatch_val);
	if (std::strcmp(dispatch_key, "dispatch") != 0) {
		out << ",\"" << dispatch_key << "\":" << JsonString(dispatch_val);
	}
	out << ",\"aot_gate_class\":" << JsonString(ToString(pp.aot_gate_class));
	out << ",\"data_feature_trust\":" << JsonString(ToString(pp.data_feature_trust));
	out << ",\"owner_component\":" << JsonString(OwnerTag(pp.owner_component));
	if (!pp.selected_variant.empty()) {
		out << ",\"selected_variant\":" << JsonString(pp.selected_variant);
	}
	out << ",\"children\":[";
	for (size_t i = 0u; i < node.children.size(); ++i) {
		if (i > 0u) {
			out << ",";
		}
		if (node.children[i]) {
			AppendExecNodeJson(out, *node.children[i], depth + 1);
		} else {
			out << "null";
		}
	}
	out << "]}";
}

void AppendOperator(JsonWriter &out, const LogicalOperator &op) {
	out << "{";
	out << "\"op\":" << JsonString(TenzzaOperatorName(op.type));

	switch (op.type) {
	case LogicalOperatorType::LOGICAL_GET: {
		auto &get = op.Cast<LogicalGet>();
		out << ",\"params\":{";
		auto table = get.GetTable();
		if (table) {
			out << "\"table\":" << JsonString(table->name);
		} else {
			out << "\"table\":null";
		}
		out << ",\"columns\":[";
		for (idx_t i = 0; i < get.projection_ids.size(); i++) {
			if (i > 0) {
				out << ",";
			}
			out << get.projection_ids[i];
		}
		out << "]";
		out << ",\"column_ids\":[";
		auto &column_ids = get.GetColumnIds();
		for (idx_t i = 0; i < column_ids.size(); i++) {
			if (i > 0) {
				out << ",";
			}
			out << column_ids[i].GetPrimaryIndex();
		}
		out << "]";
		out << "}";
		break;
	}
	case LogicalOperatorType::LOGICAL_FILTER: {
		auto &filter = op.Cast<LogicalFilter>();
		out << ",\"params\":{\"predicates\":";
		ExportExpressionList(out, filter.expressions);
		if (!filter.projection_map.empty()) {
			out << ",\"projection_map\":[";
			for (idx_t i = 0; i < filter.projection_map.size(); i++) {
				if (i > 0) {
					out << ",";
				}
				out << filter.projection_map[i];
			}
			out << "]";
		}
		out << "}";
		break;
	}
	case LogicalOperatorType::LOGICAL_PROJECTION: {
		out << ",\"params\":{\"exprs\":[";
		for (idx_t i = 0; i < op.expressions.size(); i++) {
			if (i > 0) {
				out << ",";
			}
			out << "{";
			const auto &expression = *op.expressions[i];
			const auto alias = expression.alias.empty() ? expression.ToString() : expression.alias;
			out << "\"expr\":" << ExpressionFragment{expression, &alias};
			out << ",\"alias\":" << JsonString(alias);
			out << "}";
		}
		out << "]}";
		break;
	}
	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
		auto &aggregate = op.Cast<LogicalAggregate>();
		out << ",\"params\":{\"groups\":";
		ExportExpressionList(out, aggregate.groups);
		out << ",\"aggregates\":[";
		for (idx_t i = 0; i < aggregate.expressions.size(); i++) {
			if (i > 0) {
				out << ",";
			}
			auto &expr = aggregate.expressions[i]->Cast<BoundAggregateExpression>();
			out << "{";
			out << "\"func\":" << JsonString(TenzzaAggregateName(expr.function.name, !expr.children.empty()));
			out << ",\"alias\":" << JsonString(aggregate.expressions[i]->alias.empty() ? aggregate.expressions[i]->ToString() : aggregate.expressions[i]->alias);
			out << ",\"distinct\":" << (expr.IsDistinct() ? "true" : "false");
			out << ",\"input\":";
			if (expr.children.empty()) {
				out << "null";
			} else {
				out << ExportExpression(*expr.children[0]);
			}
			if (expr.filter) {
				out << ",\"filter\":" << ExportExpression(*expr.filter);
			}
			out << "}";
		}
		out << "]}";
		break;
	}
	case LogicalOperatorType::LOGICAL_ORDER_BY: {
		auto &order = op.Cast<LogicalOrder>();
		out << ",\"params\":{\"orders\":";
		ExportOrders(out, order.orders);
		out << "}";
		break;
	}
	case LogicalOperatorType::LOGICAL_TOP_N: {
		auto &top_n = op.Cast<LogicalTopN>();
		out << ",\"params\":{\"orders\":";
		ExportOrders(out, top_n.orders);
		out << ",\"limit\":" << top_n.limit;
		out << ",\"offset\":" << top_n.offset;
		out << "}";
		break;
	}
	case LogicalOperatorType::LOGICAL_LIMIT: {
		auto &limit = op.Cast<LogicalLimit>();
		out << ",\"params\":{\"limit\":";
		ExportLimitValue(out, limit.limit_val, "null");
		out << ",\"offset\":";
		ExportLimitValue(out, limit.offset_val, "0");
		out << "}";
		break;
	}
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
		auto &join = op.Cast<LogicalComparisonJoin>();
		out << ",\"params\":{";
		out << "\"join_type\":" << JsonString(JoinTypeToString(join.join_type));
		out << ",\"conditions\":[";
		for (idx_t i = 0; i < join.conditions.size(); i++) {
			if (i > 0) {
				out << ",";
			}
			auto &condition = join.conditions[i];
			out << "{";
			out << "\"op\":" << JsonString(ExpressionTypeToString(condition.comparison));
			out << ",\"left\":" << ExportExpression(*condition.left);
			out << ",\"right\":" << ExportExpression(*condition.right);
			out << "}";
		}
		out << "]";
		out << "}";
		break;
	}
	default:
		break;
	}

	out << ",\"aot_gate_class\":" << JsonString(ToString(AotGateClass::None));
	out << ",\"data_feature_trust\":" << JsonString(ToString(DataFeatureTrust::UnverifiedEstimate));
	out << ",\"owner_component\":" << JsonString(OwnerTag(OwnerComponent::PlanAdmit));
	out << ",\"dispatch\":" << JsonString(DefaultLogicalDispatchName(op.type));
	out << ",\"children\":[";
	for (idx_t i = 0; i < op.children.size(); i++) {
		if (i > 0) {
			out << ",";
		}
		out << ExportOperator(*op.children[i]);
	}
	out << "]}";
}

} // namespace

string PlanJsonSerializer::ExportExpression(const Expression &expr) {
	string output;
	output.reserve(256);
	JsonWriter writer(output);
	AppendExpression(writer, expr);
	return output;
}

string PlanJsonSerializer::CreatePlanJson(const LogicalOperator &root) {
	string output;
	output.reserve(1024);
	JsonWriter writer(output);
	AppendOperator(writer, root);
	return output;
}

std::string SerializeExecNodePlanJson(const ExecNode &root) {
	std::string output;
	output.reserve(1024u);
	JsonWriter writer(output);
	AppendExecNodeJson(writer, root, 0);
	return output;
}

} // namespace tenzza
} // namespace duckdb
