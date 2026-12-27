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

#include <cstring>
#include <type_traits>
#include <vector>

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

namespace {

void SelectPrimaryExecNodeImpl(const ExecNode &n, int depth, const ExecNode *&best, int &best_score) {
	if (depth > 64) {
		return;
	}
	const PhysicalNodePlan &p = n.phys_plan;
	if (p.cost_selected) {
		const bool hc = p.unified_cost_selected_ms > 0.0 || p.unified_cost_alt_ms > 0.0 ||
		                !p.unified_cost_alt_strategy.empty();
		const bool br = (n.kind == ExecNodeKind::AGGREGATE || n.kind == ExecNodeKind::COMPARISON_JOIN ||
		                 n.kind == ExecNodeKind::ANY_JOIN || n.kind == ExecNodeKind::CROSS_PRODUCT ||
		                 n.kind == ExecNodeKind::DELIM_JOIN || n.kind == ExecNodeKind::ASOF_JOIN ||
		                 n.kind == ExecNodeKind::TOP_N || n.kind == ExecNodeKind::ORDER_BY ||
		                 n.kind == ExecNodeKind::WINDOW || n.kind == ExecNodeKind::DISTINCT ||
		                 n.kind == ExecNodeKind::SET_OP);
		const int sc = (hc ? 100 : 0) + (br ? 20 : 0) + (n.kind == ExecNodeKind::AGGREGATE ? 4 : 0) +
		               (static_cast<int>(p.aot_gate_class) * 4) + (!p.distribution_policy.empty() ? 5 : 0) +
		               (!p.shape_encoding_policy.empty() ? 3 : 0);
		if (sc > best_score) {
			best_score = sc;
			best = &n;
		}
	}
	for (size_t i = 0u; i < n.children.size(); ++i) {
		if (n.children[i]) {
			SelectPrimaryExecNodeImpl(*n.children[i], depth + 1, best, best_score);
		}
	}
}

void CollectExecPreorder(const ExecNode &n, int depth, std::vector<const ExecNode *> &out) {
	if (depth > 128) {
		return;
	}
	out.push_back(&n);
	for (size_t i = 0u; i < n.children.size(); ++i) {
		if (n.children[i]) {
			CollectExecPreorder(*n.children[i], depth + 1, out);
		}
	}
}

bool ExecSubtreeContains(const ExecNode *root, const ExecNode *target, int depth) {
	if (root == nullptr || target == nullptr || depth > 128) {
		return false;
	}
	if (root == target) {
		return true;
	}
	for (size_t i = 0u; i < root->children.size(); ++i) {
		if (root->children[i] && ExecSubtreeContains(root->children[i].get(), target, depth + 1)) {
			return true;
		}
	}
	return false;
}

bool ExecNodeMatchesLogicalOp(const string &op_name, const ExecNode &node) {
	if (op_name.empty()) {
		return false;
	}
	if (TenzzaOperatorName(node.original_type) == op_name) {
		return true;
	}
	switch (node.kind) {
	case ExecNodeKind::SEQ_SCAN:
	case ExecNodeKind::DIRECT_STORAGE_SCAN:
		return op_name == "TABLE_SCAN";
	case ExecNodeKind::AGGREGATE:
		return op_name == "HASH_GROUP_BY" || op_name == "AGGREGATE";
	case ExecNodeKind::FILTER:
		return op_name == "FILTER";
	case ExecNodeKind::PROJECTION:
		return op_name == "PROJECTION";
	case ExecNodeKind::ORDER_BY:
		return op_name == "ORDER_BY";
	case ExecNodeKind::TOP_N:
		return op_name == "TOP_N";
	case ExecNodeKind::LIMIT:
		return op_name == "LIMIT";
	case ExecNodeKind::COMPARISON_JOIN:
	case ExecNodeKind::DELIM_JOIN:
	case ExecNodeKind::ANY_JOIN:
		return op_name == "JOIN";
	case ExecNodeKind::ASOF_JOIN:
		return op_name == "JOIN" || op_name == "ASOF_JOIN";
	case ExecNodeKind::CROSS_PRODUCT:
		return op_name == "CROSS_PRODUCT" || op_name == "JOIN";
	case ExecNodeKind::WINDOW:
		return op_name == "WINDOW";
	case ExecNodeKind::DISTINCT:
		return op_name == "DISTINCT";
	case ExecNodeKind::SET_OP:
		return op_name == "UNION" || op_name == "EXCEPT" || op_name == "INTERSECT" || op_name == "SET_OP";
	case ExecNodeKind::DELIM_GET:
		return op_name == "COLUMN_DATA_SCAN" || op_name == "DELIM_GET";
	case ExecNodeKind::MATERIALIZED_CTE:
		return op_name == "MATERIALIZED_CTE";
	case ExecNodeKind::CTE_REF:
		return op_name == "CTE_REF";
	case ExecNodeKind::CHUNK_GET:
		return op_name == "CHUNK_GET";
	case ExecNodeKind::DUMMY_SCAN:
		return op_name == "DUMMY_SCAN";
	case ExecNodeKind::EMPTY_RESULT:
		return op_name == "EMPTY_RESULT";
	case ExecNodeKind::EXPRESSION_GET:
		return op_name == "EXPRESSION_GET";
	}
	return false;
}

bool IsOverlayAttrKey(const string &k) {
	return k == "aot_gate_class" || k == "data_feature_trust" || k == "owner_component" ||
	       k == "dispatch" || k == "scan_dispatch" || k == "agg_dispatch" ||
	       k == "join_dispatch" || k == "window_dispatch" || k == "sort_dispatch" ||
	       k == "distinct_dispatch" || k == "setop_dispatch";
}

void SkipJsonWs(const string &s, size_t &pos) {
	while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
		++pos;
	}
}

int HexDigitValue(char c) {
	if (c >= '0' && c <= '9') return c - '0';
	if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
	return -1;
}

bool ParseJsonStringToken(const string &s, size_t &pos, string *decoded_out) {
	if (pos >= s.size() || s[pos] != '"') {
		return false;
	}
	++pos;
	if (decoded_out) {
		decoded_out->clear();
	}
	while (pos < s.size()) {
		const char c = s[pos++];
		if (c == '"') {
			return true;
		}
		if (c == '\\') {
			if (pos >= s.size()) {
				return false;
			}
			const char esc = s[pos++];
			if (esc == 'u') {
				if (pos + 4u > s.size()) {
					return false;
				}
				int code = 0;
				for (size_t i = 0u; i < 4u; ++i) {
					const int d = HexDigitValue(s[pos + i]);
					if (d < 0) {
						return false;
					}
					code = (code << 4) | d;
				}
				pos += 4u;
				if (decoded_out) {
					decoded_out->push_back(code < 0x80 ? static_cast<char>(code) : '?');
				}
			} else if (decoded_out) {
				switch (esc) {
				case '"': decoded_out->push_back('"'); break;
				case '\\': decoded_out->push_back('\\'); break;
				case '/': decoded_out->push_back('/'); break;
				case 'b': decoded_out->push_back('\b'); break;
				case 'f': decoded_out->push_back('\f'); break;
				case 'n': decoded_out->push_back('\n'); break;
				case 'r': decoded_out->push_back('\r'); break;
				case 't': decoded_out->push_back('\t'); break;
				default: decoded_out->push_back(esc); break;
				}
			}
		} else if (decoded_out) {
			decoded_out->push_back(c);
		}
	}
	return false;
}

bool SkipJsonValueToken(const string &s, size_t &pos, int depth) {
	if (depth > 256) {
		return false;
	}
	SkipJsonWs(s, pos);
	if (pos >= s.size()) {
		return false;
	}
	const char c = s[pos];
	if (c == '"') {
		return ParseJsonStringToken(s, pos, nullptr);
	}
	if (c == '{') {
		++pos;
		SkipJsonWs(s, pos);
		if (pos < s.size() && s[pos] == '}') {
			++pos;
			return true;
		}
		while (pos < s.size()) {
			SkipJsonWs(s, pos);
			if (!ParseJsonStringToken(s, pos, nullptr)) {
				return false;
			}
			SkipJsonWs(s, pos);
			if (pos >= s.size() || s[pos] != ':') {
				return false;
			}
			++pos;
			if (!SkipJsonValueToken(s, pos, depth + 1)) {
				return false;
			}
			SkipJsonWs(s, pos);
			if (pos >= s.size()) {
				return false;
			}
			if (s[pos] == ',') {
				++pos;
				continue;
			}
			if (s[pos] == '}') {
				++pos;
				return true;
			}
			return false;
		}
		return false;
	}
	if (c == '[') {
		++pos;
		SkipJsonWs(s, pos);
		if (pos < s.size() && s[pos] == ']') {
			++pos;
			return true;
		}
		while (pos < s.size()) {
			if (!SkipJsonValueToken(s, pos, depth + 1)) {
				return false;
			}
			SkipJsonWs(s, pos);
			if (pos >= s.size()) {
				return false;
			}
			if (s[pos] == ',') {
				++pos;
				continue;
			}
			if (s[pos] == ']') {
				++pos;
				return true;
			}
			return false;
		}
		return false;
	}
	if (c == 't') {
		if (s.compare(pos, 4u, "true") == 0) {
			pos += 4u;
			return true;
		}
		return false;
	}
	if (c == 'f') {
		if (s.compare(pos, 5u, "false") == 0) {
			pos += 5u;
			return true;
		}
		return false;
	}
	if (c == 'n') {
		if (s.compare(pos, 4u, "null") == 0) {
			pos += 4u;
			return true;
		}
		return false;
	}
	if (c == '-' || (c >= '0' && c <= '9')) {
		if (c == '-') {
			++pos;
		}
		if (pos >= s.size()) {
			return false;
		}
		if (s[pos] == '0') {
			++pos;
		} else if (s[pos] >= '1' && s[pos] <= '9') {
			while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
				++pos;
			}
		} else {
			return false;
		}
		if (pos < s.size() && s[pos] == '.') {
			++pos;
			if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
				return false;
			}
			while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
				++pos;
			}
		}
		if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
			++pos;
			if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
				++pos;
			}
			if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
				return false;
			}
			while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
				++pos;
			}
		}
		return true;
	}
	return false;
}

struct JsonMemberSpan {
	string key;
	size_t val_start;
	size_t val_end;
};

struct ExecOverlayContext {
	const ExecNode &exec_root;
	const ExecNode *primary_exec;
	std::vector<const ExecNode *> preorder;
	std::vector<bool> used;

	explicit ExecOverlayContext(const ExecNode &root)
	    : exec_root(root), primary_exec(PlanJsonSerializer::SelectPrimaryExecNode(root)) {
		CollectExecPreorder(root, 0, preorder);
		used.assign(preorder.size(), false);
	}

	size_t FindIndex(const ExecNode *ptr) const {
		for (size_t i = 0u; i < preorder.size(); ++i) {
			if (preorder[i] == ptr) {
				return i;
			}
		}
		return preorder.size();
	}

	const ExecNode *MatchChild(const string &op_name, const ExecNode *parent_nav, size_t child_idx) {
		if (parent_nav != nullptr && child_idx < parent_nav->children.size() &&
		    parent_nav->children[child_idx] &&
		    ExecNodeMatchesLogicalOp(op_name, *parent_nav->children[child_idx])) {
			const size_t idx = FindIndex(parent_nav->children[child_idx].get());
			if (idx < used.size() && !used[idx]) {
				used[idx] = true;
				return preorder[idx];
			}
		}
		if (parent_nav != nullptr) {
			for (size_t i = 0u; i < preorder.size(); ++i) {
				if (!used[i] && ExecNodeMatchesLogicalOp(op_name, *preorder[i]) &&
				    ExecSubtreeContains(parent_nav, preorder[i], 0)) {
					used[i] = true;
					return preorder[i];
				}
			}
		}
		for (size_t i = 0u; i < preorder.size(); ++i) {
			if (!used[i] && ExecNodeMatchesLogicalOp(op_name, *preorder[i])) {
				used[i] = true;
				return preorder[i];
			}
		}
		return nullptr;
	}
};

bool RewritePlanOperatorObject(const string &src, size_t &pos, bool is_root, size_t child_idx,
                               const ExecNode *parent_nav, ExecOverlayContext &ctx, int depth,
                               string &out) {
	if (depth > 128) {
		return false;
	}
	SkipJsonWs(src, pos);
	if (pos >= src.size() || src[pos] != '{') {
		return false;
	}
	++pos;
	SkipJsonWs(src, pos);

	std::vector<JsonMemberSpan> members;
	if (pos < src.size() && src[pos] == '}') {
		++pos;
	} else {
		while (pos < src.size()) {
			SkipJsonWs(src, pos);
			JsonMemberSpan mem;
			if (!ParseJsonStringToken(src, pos, &mem.key)) {
				return false;
			}
			SkipJsonWs(src, pos);
			if (pos >= src.size() || src[pos] != ':') {
				return false;
			}
			++pos;
			SkipJsonWs(src, pos);
			mem.val_start = pos;
			if (!SkipJsonValueToken(src, pos, 0)) {
				return false;
			}
			mem.val_end = pos;
			members.push_back(std::move(mem));
			SkipJsonWs(src, pos);
			if (pos >= src.size()) {
				return false;
			}
			if (src[pos] == ',') {
				++pos;
				continue;
			}
			if (src[pos] == '}') {
				++pos;
				break;
			}
			return false;
		}
	}

	string op_name;
	for (size_t i = 0u; i < members.size(); ++i) {
		if (members[i].key == "op") {
			size_t op_pos = members[i].val_start;
			(void)ParseJsonStringToken(src, op_pos, &op_name);
			break;
		}
	}

	const ExecNode *nav_node = nullptr;
	if (is_root) {
		if (ExecNodeMatchesLogicalOp(op_name, ctx.exec_root)) {
			nav_node = &ctx.exec_root;
			if (!ctx.used.empty()) {
				ctx.used[0] = true;
			}
		}
	} else {
		nav_node = ctx.MatchChild(op_name, parent_nav, child_idx);
	}
	const ExecNode *attr_node =
	    is_root ? ctx.primary_exec : (nav_node != nullptr ? nav_node : (parent_nav != nullptr ? parent_nav : ctx.primary_exec));

	JsonWriter writer(out);
	out.push_back('{');
	bool wrote_any = false;
	bool wrote_attr = false;
	auto emit_attr_fields = [&]() {
		if (attr_node == nullptr) {
			return;
		}
		const PhysicalNodePlan &pp = attr_node->phys_plan;
		const char *dkey = ActiveDispatchFieldKey(attr_node->kind);
		const char *dval = ActiveDispatchName(attr_node->kind, pp);
		auto emit_kv = [&](const char *k, const char *v) {
			if (wrote_any) {
				out.push_back(',');
			}
			wrote_any = true;
			writer << JsonString(string(k)) << ":" << JsonString(string(v));
		};
		emit_kv("aot_gate_class", ToString(pp.aot_gate_class));
		emit_kv("data_feature_trust", ToString(pp.data_feature_trust));
		emit_kv("owner_component", OwnerTag(pp.owner_component));
		emit_kv("dispatch", dval);
		if (std::strcmp(dkey, "dispatch") != 0) {
			emit_kv(dkey, dval);
		}
	};

	const ExecNode *child_parent_nav = (nav_node != nullptr) ? nav_node : parent_nav;
	for (size_t i = 0u; i < members.size(); ++i) {
		const JsonMemberSpan &m = members[i];
		if (IsOverlayAttrKey(m.key)) {
			if (!wrote_attr) {
				emit_attr_fields();
				wrote_attr = true;
			}
			continue;
		}
		if (m.key == "children") {
			if (!wrote_attr) {
				emit_attr_fields();
				wrote_attr = true;
			}
			if (wrote_any) {
				out.push_back(',');
			}
			wrote_any = true;
			writer << "\"children\":[";
			size_t cpos = m.val_start;
			SkipJsonWs(src, cpos);
			if (cpos >= m.val_end || src[cpos] != '[') {
				return false;
			}
			++cpos;
			SkipJsonWs(src, cpos);
			size_t ci = 0u;
			if (cpos < m.val_end && src[cpos] == ']') {
				++cpos;
			} else {
				while (cpos < m.val_end) {
					if (ci > 0u) {
						out.push_back(',');
					}
					SkipJsonWs(src, cpos);
					if (cpos < m.val_end && src[cpos] == '{') {
						if (!RewritePlanOperatorObject(src, cpos, false, ci, child_parent_nav, ctx,
						                               depth + 1, out)) {
							return false;
						}
					} else {
						const size_t el_start = cpos;
						if (!SkipJsonValueToken(src, cpos, 0)) {
							return false;
						}
						out.append(src, el_start, cpos - el_start);
					}
					++ci;
					SkipJsonWs(src, cpos);
					if (cpos >= m.val_end) {
						return false;
					}
					if (src[cpos] == ',') {
						++cpos;
						continue;
					}
					if (src[cpos] == ']') {
						++cpos;
						break;
					}
					return false;
				}
			}
			out.push_back(']');
			continue;
		}
		if (wrote_any) {
			out.push_back(',');
		}
		wrote_any = true;
		writer << JsonString(m.key) << ":";
		out.append(src, m.val_start, m.val_end - m.val_start);
	}
	if (!wrote_attr) {
		emit_attr_fields();
	}
	out.push_back('}');
	return true;
}

} // namespace

const ExecNode *PlanJsonSerializer::SelectPrimaryExecNode(const ExecNode &exec_root) {
	const ExecNode *best = nullptr;
	int best_score = -1;
	SelectPrimaryExecNodeImpl(exec_root, 0, best, best_score);
	return best != nullptr ? best : &exec_root;
}

string PlanJsonSerializer::OverlayExecAttribution(const string &logical_plan_json, const ExecNode &exec_root) {
	if (logical_plan_json.empty()) {
		return logical_plan_json;
	}
	ExecOverlayContext ctx(exec_root);
	string out;
	out.reserve(logical_plan_json.size() + 256u);
	size_t pos = 0u;
	if (!RewritePlanOperatorObject(logical_plan_json, pos, true, 0u, nullptr, ctx, 0, out)) {
		return logical_plan_json;
	}
	SkipJsonWs(logical_plan_json, pos);
	if (pos != logical_plan_json.size()) {
		return logical_plan_json;
	}
	return out;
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
