#include "tqex_optimizer_hook.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "runtime/direct_storage_gpu_scan.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/kernel_registry.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/physical_gpu_fragment.hpp"
#include "runtime/table_cache_invalidation.hpp"
#include "storage/tzdb_cpu_exec.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex_execution_mode.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/physical_tqex_execution.hpp"
#include "tqex/resident_column_page_cache.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex/native_phase_scope.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/execution/operator/projection/physical_projection.hpp"
#include "duckdb/execution/operator/scan/physical_table_scan.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_execute.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_prepare.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#if __has_include("duckdb/main/extension_callback_manager.hpp")
#define TQEX_DUCKDB_HAS_EXTENSION_CALLBACK_MANAGER 1
#endif

namespace duckdb {
namespace tqex {

namespace {

constexpr const char *TQEX_STATE_KEY = "tqex_optimizer_hook";
constexpr const char *TQEX_STATUS_FUNCTION = "tqex_hook_status";
constexpr const char *TQEX_STORAGE_STATS_FUNCTION = "tqex_storage_stats";
constexpr const char *TQEX_WARMUP_RUNTIME_FUNCTION = "tqex_warmup_runtime";
constexpr const char *TENZZA_PIN_FUNCTION = "tenzza_pin";
constexpr const char *TENZZA_UNPIN_FUNCTION = "tenzza_unpin";
constexpr const char *TQEX_WRITE_TZDB_FUNCTION = "tqex_write_tzdb";
constexpr const char *TQEX_APPEND_TZDB_FUNCTION = "tqex_append_tzdb";
constexpr const char *TQEX_TZDB_INFO_FUNCTION = "tqex_tzdb_info";
constexpr const char *TQEX_SCAN_TZDB_FUNCTION = "tqex_scan_tzdb";

string NativePlanKindDefaultOperatorFamily(NativePlanKind kind) {
    switch (kind) {
    case NativePlanKind::STAGE_GRAPH:
        return "tcr_stage_graph";
    case NativePlanKind::LINEAR_AGGREGATE_SCAN:
        return "tcr_linear_aggregate_scan";
    case NativePlanKind::JOIN_UNGROUPED_AGGREGATE:
        return "tcr_join_ungrouped_aggregate";
    case NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE:
        return "tcr_persistent_join_decimal_agg";
    case NativePlanKind::UNGROUPED_AGGREGATE_SCAN:
        return "tcr_ungrouped_aggregate_scan";
    case NativePlanKind::GROUPED_AGGREGATE_SCAN:
        return "tcr_grouped_aggregate_scan";
    case NativePlanKind::FILTERED_SCAN:
        return "tcr_filtered_scan";
    case NativePlanKind::ORDERED_FILTERED_SCAN:
        return "tcr_ordered_filtered_scan";
    case NativePlanKind::CONSTANT_ROW:
        return "tcr_constant_row";
    case NativePlanKind::EMPTY_RESULT:
        return "tcr_empty_result";
    default:
        return "tcr_expression_get";
    }
}

bool PhysicalPlanContainsStatusFunction(const PhysicalOperator &op);

bool TqexHookEnabledForConnection(ClientContext &context) {
    auto state = context.registered_state->Get<TqexClientContextState>(
        TQEX_STATE_KEY);
    return state && state->IsHookOptedIn();
}

uint64_t NextPreparedOwnerGeneration() {
    static std::atomic<uint64_t> sequence(1);
    auto next = sequence.load(std::memory_order_relaxed);
    do {
        if (next == std::numeric_limits<uint64_t>::max()) {
            throw OutOfRangeException("TQEX prepared owner generation exhausted");
        }
    } while (!sequence.compare_exchange_weak(next, next + 1, std::memory_order_relaxed));
    return next;
}

bool IsPreparedPolicyBarrier(StatementType type) {
    // This runs before mode/opt-in early returns, including raw chained SET.
    // PREPARE itself does not change a policy and must not invalidate siblings.
    return type != StatementType::SELECT_STATEMENT && type != StatementType::PREPARE_STATEMENT &&
           type != StatementType::EXECUTE_STATEMENT && type != StatementType::EXPLAIN_STATEMENT;
}

string PreparedPolicyFingerprint(ClientContext &context) {
    string fingerprint = "prepared-policy-v1:autocommit=" + std::to_string(context.transaction.IsAutoCommit()) +
                         ":hook=" + std::to_string(TqexHookEnabledForConnection(context));
    // Native memory lookups, not SQL queries. Local control statements also
    // bump the epoch, even when a setting is changed back to its old value.
    for (const char *name : {"tqex_execution_mode", "tqex_device", "tqex_required", "tqex_expression_fusion",
             "tqex_grouped_update_many", "tqex_cuda_graph", "tqex_string_dictionary_cache", "tqex_resident_column_cache",
             "tqex_execution_cache", "threads", "memory_limit", "temp_directory", "TimeZone", "search_path", "schema",
             "default_collation", "default_null_order", "default_order", "preserve_insertion_order", "disabled_optimizers"}) {
        Value value;
        fingerprint += ":" + string(name) + "=";
        if (context.TryGetCurrentSetting(name, value)) {
            const auto type = value.type().ToString();
            const auto text = value.ToString();
            fingerprint += std::to_string(type.size()) + ":" + type + std::to_string(text.size()) + ":" + text;
        } else {
            fingerprint += "unavailable";
        }
    }
    fingerprint += ":forced_variant=" + KernelSelector::ActiveForcedVariantEnv();
    return fingerprint;
}

bool HasVarcharGroupedKey(const NativePlan &plan) {
    if (plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    for (size_t i = 0; i < plan.grouped_keys.size(); ++i) {
        if (plan.grouped_keys[i].logical_type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    return false;
}

bool HasStringDistinctAggregate(const NativePlan &plan) {
    for (size_t i = 0; i < plan.aggregates.size(); ++i) {
        if (plan.aggregates[i].string_distinct) {
            return true;
        }
    }
    return false;
}

bool IsForcedVariantCompatibleWithPlan(const NativePlan &plan,
                                       const PhysicalKernelDescriptor &desc,
                                       bool is_cpu_device) {
    if (is_cpu_device && !desc.supports_cpu) {
        return false;
    }
    switch (plan.kind) {
    case NativePlanKind::GROUPED_AGGREGATE_SCAN:
        if (desc.op_class == LogicalOpClass::GROUPED_AGG) {
            return true;
        }
        if (desc.op_class == LogicalOpClass::STRING_OP) {
            return !plan.string_filters.empty() || !plan.string_transforms.empty() ||
                   static_cast<bool>(plan.string_case) || HasVarcharGroupedKey(plan);
        }
        if (desc.op_class == LogicalOpClass::SORT_TOPN) {
            return plan.grouped_limit > 0 && !plan.grouped_order_sources.empty();
        }
        if (desc.op_class == LogicalOpClass::LIMIT_OFFSET) {
            return plan.grouped_limit > 0;
        }
        if (desc.op_class == LogicalOpClass::SCAN_FILTER) {
            return !plan.filter_clauses.empty();
        }
        return false;
    case NativePlanKind::UNGROUPED_AGGREGATE_SCAN:
        if (desc.op_class == LogicalOpClass::UNGROUPED_AGG) {
            return true;
        }
        if (desc.op_class == LogicalOpClass::STRING_OP) {
            return !plan.string_filters.empty() || !plan.string_transforms.empty() ||
                   static_cast<bool>(plan.string_case) || HasStringDistinctAggregate(plan);
        }
        if (desc.op_class == LogicalOpClass::SCAN_FILTER) {
            return !plan.filter_clauses.empty();
        }
        return false;
    case NativePlanKind::LINEAR_AGGREGATE_SCAN:
        return desc.op_class == LogicalOpClass::EXPR_EVAL ||
               desc.op_class == LogicalOpClass::UNGROUPED_AGG ||
               (desc.op_class == LogicalOpClass::SCAN_FILTER && !plan.filter_clauses.empty());
    case NativePlanKind::FILTERED_SCAN:
        if (desc.op_class == LogicalOpClass::SCAN_FILTER) {
            return true;
        }
        if (desc.op_class == LogicalOpClass::STRING_OP) {
            return !plan.string_filters.empty() || !plan.string_transforms.empty();
        }
        if (desc.op_class == LogicalOpClass::EXPR_EVAL) {
            return !plan.expression_instructions.empty();
        }
        return false;
    case NativePlanKind::ORDERED_FILTERED_SCAN:
        if (desc.op_class == LogicalOpClass::SORT_TOPN) {
            return true;
        }
        if (desc.op_class == LogicalOpClass::SCAN_FILTER) {
            return !plan.filter_clauses.empty();
        }
        if (desc.op_class == LogicalOpClass::STRING_OP) {
            return !plan.string_filters.empty();
        }
        if (desc.op_class == LogicalOpClass::LIMIT_OFFSET) {
            return plan.ordered_limit > 0;
        }
        return false;
    case NativePlanKind::CONSTANT_ROW:
        return desc.op_class == LogicalOpClass::EXPR_EVAL;
    case NativePlanKind::EMPTY_RESULT:
        return desc.op_class == LogicalOpClass::SCAN_FILTER;
    case NativePlanKind::JOIN_UNGROUPED_AGGREGATE:
    case NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE:
        return desc.op_class == LogicalOpClass::HASH_JOIN ||
               desc.op_class == LogicalOpClass::UNGROUPED_AGG;
    case NativePlanKind::STAGE_GRAPH:
        return desc.op_class == LogicalOpClass::HASH_JOIN ||
               desc.op_class == LogicalOpClass::GROUPED_AGG ||
               desc.op_class == LogicalOpClass::UNGROUPED_AGG ||
               desc.op_class == LogicalOpClass::SCAN_FILTER ||
               desc.op_class == LogicalOpClass::EXPR_EVAL ||
               desc.op_class == LogicalOpClass::SORT_TOPN ||
               desc.op_class == LogicalOpClass::STRING_OP ||
               desc.op_class == LogicalOpClass::LIMIT_OFFSET;
    default:
        return false;
    }
}

void CollectPreparedNativeOwners(const PhysicalOperator &op, vector<const PhysicalTqexExecution *> &owners) {
    // References exist only for the callback's live PreparedStatementData
    // owner; no pointer or address is retained in the context between calls.
    if (const auto *native = dynamic_cast<const PhysicalTqexExecution *>(&op)) {
        owners.push_back(native);
        return;
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            CollectPreparedNativeOwners(prepare.prepared->physical_plan->Root(), owners);
        }
        return;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        CollectPreparedNativeOwners(op.Cast<PhysicalExecute>().plan, owners);
        return;
    }
    for (const auto &child : op.GetChildren()) CollectPreparedNativeOwners(child.get(), owners);
}

struct BaseColumnIdentity {
    idx_t table_index;
    idx_t physical_column_id;
    LogicalType type;
};

bool SameBaseColumn(const BaseColumnIdentity &left, const BaseColumnIdentity &right) {
    return left.table_index == right.table_index &&
           left.physical_column_id == right.physical_column_id;
}

class BaseColumnResolver {
public:
    explicit BaseColumnResolver(LogicalOperator &plan) {
        Collect(plan);
    }

    bool Resolve(const BoundColumnRefExpression &column, BaseColumnIdentity &result) const {
        if (column.depth != 0 || IsAmbiguous(column.binding)) {
            return false;
        }
        auto it = bindings.find(PackKey(column.binding));
        if (it != bindings.end()) {
            result = it->second;
            return true;
        }
        return false;
    }

    static bool IsLosslessInternalCompressionFunction(const BoundFunctionExpression &fn) {
        const auto &name = fn.function.name;
        if (fn.children.empty()) {
            return false;
        }
        return name == "__internal_compress_integral_utinyint" ||
               name == "__internal_compress_integral_usmallint" ||
               name == "__internal_compress_integral_uinteger" ||
               name == "__internal_compress_integral_ubigint" ||
               name == "__internal_decompress_integral_smallint" ||
               name == "__internal_decompress_integral_integer" ||
               name == "__internal_decompress_integral_bigint" ||
               name == "__internal_decompress_integral_hugeint" ||
               name == "__internal_decompress_integral_usmallint" ||
               name == "__internal_decompress_integral_uinteger" ||
               name == "__internal_decompress_integral_ubigint" ||
               name == "__internal_decompress_integral_uhugeint" ||
               name == "__internal_compress_string_utinyint" ||
               name == "__internal_compress_string_usmallint" ||
               name == "__internal_compress_string_uinteger" ||
               name == "__internal_compress_string_ubigint" ||
               name == "__internal_compress_string_hugeint" ||
               name == "__internal_decompress_string";
    }

    bool ResolveExpression(const Expression &expression,
                           BaseColumnIdentity &result) const {
        if (expression.GetExpressionClass() ==
            ExpressionClass::BOUND_COLUMN_REF) {
            return Resolve(expression.Cast<BoundColumnRefExpression>(), result);
        }
        if (expression.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            auto &fn = expression.Cast<BoundFunctionExpression>();
            if (IsLosslessInternalCompressionFunction(fn)) {
                return ResolveExpression(*fn.children[0], result);
            }
            return false;
        }
        if (expression.GetExpressionClass() != ExpressionClass::BOUND_CAST) {
            return false;
        }
        auto &cast = expression.Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child->return_type.IsIntegral() ||
            !cast.return_type.IsIntegral() ||
            !BoundCastExpression::CastIsInvertible(cast.child->return_type,
                                                   cast.return_type)) {
            return false;
        }
        return ResolveExpression(*cast.child, result);
    }

private:
    static uint64_t PackKey(const ColumnBinding &binding) {
        return (static_cast<uint64_t>(binding.table_index) << 32u) |
               static_cast<uint64_t>(binding.column_index);
    }

    void Add(ColumnBinding binding, BaseColumnIdentity identity) {
        const uint64_t key = PackKey(binding);
        auto it = bindings.find(key);
        if (it != bindings.end()) {
            if (!SameBaseColumn(it->second, identity)) {
                ambiguous_bindings.insert(key);
            }
            return;
        }
        bindings.emplace(key, std::move(identity));
    }

    bool IsAmbiguous(const ColumnBinding &binding) const {
        return ambiguous_bindings.find(PackKey(binding)) != ambiguous_bindings.end();
    }

    void Collect(LogicalOperator &op) {
        for (auto &child : op.children) {
            Collect(*child);
        }
        if (op.type == LogicalOperatorType::LOGICAL_GET) {
            auto &get = op.Cast<LogicalGet>();
            auto &column_ids = get.GetColumnIds();
            bindings.reserve(bindings.size() + column_ids.size());
            for (idx_t index = 0; index < column_ids.size(); index++) {
                const auto &column_id = column_ids[index];
                if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
                    continue;
                }
                Add(ColumnBinding(get.table_index, index),
                    BaseColumnIdentity {get.table_index, column_id.GetPrimaryIndex(),
                                        get.GetColumnType(column_id)});
            }
            return;
        }
        if (op.type != LogicalOperatorType::LOGICAL_PROJECTION) {
            return;
        }
        auto &projection = op.Cast<LogicalProjection>();
        bindings.reserve(bindings.size() + projection.expressions.size());
        for (idx_t index = 0; index < projection.expressions.size(); index++) {
            BaseColumnIdentity identity;
            if (ResolveExpression(*projection.expressions[index], identity)) {
                Add(ColumnBinding(projection.table_index, index), std::move(identity));
            }
        }
    }

private:
    std::unordered_map<uint64_t, BaseColumnIdentity> bindings;
    std::unordered_set<uint64_t> ambiguous_bindings;
};

bool PlanContainsOperatorType(const LogicalOperator &op, LogicalOperatorType target_type) {
    if (op.type == target_type) {
        return true;
    }
    for (const auto &child : op.children) {
        if (child && PlanContainsOperatorType(*child, target_type)) {
            return true;
        }
    }
    return false;
}

bool ContainsIntegralConstant(const Expression &expression) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &constant = expression.Cast<BoundConstantExpression>();
        return !constant.value.IsNull() && constant.value.type().IsIntegral();
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        if (!found && ContainsIntegralConstant(child)) {
            found = true;
        }
    });
    return found;
}

void AddFilterColumn(const BaseColumnIdentity &identity, vector<TqexSemanticFilterColumn> &columns) {
    for (auto &column : columns) {
        if (column.table_index == identity.table_index &&
            column.physical_column_id == identity.physical_column_id) {
            return;
        }
    }
    TqexSemanticFilterColumn column;
    column.table_index = identity.table_index;
    column.physical_column_id = identity.physical_column_id;
    column.column_type = identity.type;
    columns.push_back(std::move(column));
}

void RecordPassthroughColumns(const Expression &expression,
                              const BaseColumnResolver &resolver,
                              TqexSemanticFilterCapture &capture) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BaseColumnIdentity identity;
        if (!resolver.Resolve(expression.Cast<BoundColumnRefExpression>(), identity)) {
            capture.has_unresolved_ambiguity = true;
        } else {
            AddFilterColumn(identity, capture.passthrough_columns);
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        RecordPassthroughColumns(child, resolver, capture);
    });
}

bool IsConstantFilterComparison(ExpressionType comparison) {
    switch (comparison) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_LESSTHAN:
    case ExpressionType::COMPARE_GREATERTHAN:
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return true;
    default:
        return false;
    }
}

bool IsExactSurvivalWhitelistedFilter(const Expression &expression) {
    return expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
           (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
            expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR);
}

bool ContainsResolvedBaseColumn(const Expression &expression,
                                const BaseColumnResolver &resolver) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BaseColumnIdentity identity;
        return resolver.Resolve(expression.Cast<BoundColumnRefExpression>(),
                                identity);
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(
        expression, [&](const Expression &child) {
            if (!found && ContainsResolvedBaseColumn(child, resolver)) {
                found = true;
            }
        });
    return found;
}

bool HasAmbiguousIntegralFilterConstant(
    const Expression &expression, const BaseColumnResolver &resolver) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        auto &comparison = expression.Cast<BoundComparisonExpression>();
        const bool left_has_base =
            ContainsResolvedBaseColumn(*comparison.left, resolver);
        const bool right_has_base =
            ContainsResolvedBaseColumn(*comparison.right, resolver);
        BaseColumnIdentity direct_left;
        BaseColumnIdentity direct_right;
        const bool left_is_direct =
            resolver.ResolveExpression(*comparison.left, direct_left);
        const bool right_is_direct =
            resolver.ResolveExpression(*comparison.right, direct_right);
        return (left_has_base && comparison.right->IsFoldable() &&
                (ContainsIntegralConstant(*comparison.right) ||
                 (!left_is_direct && comparison.left->return_type.IsNumeric()))) ||
               (right_has_base && comparison.left->IsFoldable() &&
                (ContainsIntegralConstant(*comparison.left) ||
                 (!right_is_direct && comparison.right->return_type.IsNumeric())));
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expression.GetExpressionType() != ExpressionType::COMPARE_IN) {
        return false;
    }
    auto &in = expression.Cast<BoundOperatorExpression>();
    if (in.children.size() < 2 ||
        !ContainsResolvedBaseColumn(*in.children[0], resolver)) {
        return false;
    }
    for (idx_t index = 1; index < in.children.size(); index++) {
        if (in.children[index]->IsFoldable() &&
            ContainsIntegralConstant(*in.children[index])) {
            return true;
        }
    }
    return false;
}

void MarkIncompleteFilterCapture(const Expression &expression,
                                 const BaseColumnResolver &resolver,
                                 TqexSemanticFilterCapture &capture) {
    if (!ContainsResolvedBaseColumn(expression, resolver)) {
        return;
    }
    capture.complete = false;
    const bool whitelisted = IsExactSurvivalWhitelistedFilter(expression);
    capture.incomplete_allows_exact_survival =
        capture.incomplete_allows_exact_survival &&
        whitelisted;
    if (whitelisted) {
        capture.passthrough_expressions.push_back(expression.Copy());
    }
    RecordPassthroughColumns(expression, resolver, capture);
}

void CaptureExactSurvivalExpression(const Expression &expression,
                                    const BaseColumnResolver &resolver,
                                    TqexSemanticFilterCapture &capture) {
    capture.complete = false;
    capture.passthrough_expressions.push_back(expression.Copy());
    RecordPassthroughColumns(expression, resolver, capture);
}

bool TryGetStrictConstant(const Expression &expression, Value &result) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &constant = expression.Cast<BoundConstantExpression>();
        if (constant.value.IsNull()) {
            return false;
        }
        result = constant.value.Copy();
        return true;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CAST) {
        return false;
    }
    auto &cast = expression.Cast<BoundCastExpression>();
    if (cast.try_cast || cast.child->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &constant = cast.child->Cast<BoundConstantExpression>();
    if (constant.value.IsNull()) {
        return false;
    }
    try {
        result = constant.value.DefaultCastAs(expression.return_type, true);
        return true;
    } catch (...) {
        return false;
    }
}

bool TryGetFoldableConstant(ClientContext &context,
                            const Expression &expression, Value &result) {
    if (TryGetStrictConstant(expression, result)) {
        return true;
    }
    if (!expression.IsFoldable()) {
        return false;
    }
    try {
        if (!ExpressionExecutor::TryEvaluateScalar(context, expression, result) ||
            result.IsNull()) {
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

string CanonicalColumnComparison(const BaseColumnIdentity &column,
                                 ExpressionType comparison, const Value &constant) {
    Value normalized;
    try {
        normalized = constant.DefaultCastAs(column.type, true);
    } catch (...) {
        return string();
    }
    return to_string(column.table_index) + ":" +
           to_string(column.physical_column_id) + ":" +
           column.type.ToString() + ":" +
           to_string(static_cast<uint8_t>(comparison)) + ":" +
           normalized.type().ToString() + ":" + normalized.ToSQLString();
}

bool CanonicalSemanticFilter(ClientContext &context,
                             const Expression &expression,
                             const BaseColumnResolver &resolver, string &result) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        IsConstantFilterComparison(expression.GetExpressionType())) {
        auto &comparison = expression.Cast<BoundComparisonExpression>();
        Value constant;
        auto comparison_type = comparison.GetExpressionType();
        BaseColumnIdentity identity;
        if (TryGetFoldableConstant(context, *comparison.right, constant) &&
            resolver.ResolveExpression(*comparison.left, identity)) {
        } else if (TryGetFoldableConstant(context, *comparison.left, constant) &&
                   resolver.ResolveExpression(*comparison.right, identity)) {
            comparison_type = FlipComparisonExpression(comparison_type);
        } else {
            return false;
        }
        result = CanonicalColumnComparison(identity, comparison_type, constant);
        return !result.empty();
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        expression.GetExpressionType() == ExpressionType::COMPARE_IN) {
        auto &in = expression.Cast<BoundOperatorExpression>();
        if (in.children.size() < 2 || in.children.size() >= 6) {
            return false;
        }
        BaseColumnIdentity identity;
        if (!resolver.ResolveExpression(*in.children[0], identity)) {
            return false;
        }
        vector<string> children;
        for (idx_t index = 1; index < in.children.size(); index++) {
            Value constant;
            if (!TryGetFoldableConstant(context, *in.children[index], constant)) {
                return false;
            }
            auto child = CanonicalColumnComparison(
                identity, ExpressionType::COMPARE_EQUAL, constant);
            if (child.empty()) {
                return false;
            }
            children.push_back(std::move(child));
        }
        std::sort(children.begin(), children.end());
        children.erase(std::unique(children.begin(), children.end()),
                       children.end());
        result = "OR{" + StringUtil::Join(children, ";") + "}";
        return true;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION ||
        (expression.GetExpressionType() != ExpressionType::CONJUNCTION_AND &&
         expression.GetExpressionType() != ExpressionType::CONJUNCTION_OR)) {
        return false;
    }
    auto &conjunction = expression.Cast<BoundConjunctionExpression>();
    vector<string> children;
    for (auto &child_expression : conjunction.children) {
        string child;
        if (!CanonicalSemanticFilter(context, *child_expression, resolver, child)) {
            return false;
        }
        children.push_back(std::move(child));
    }
    std::sort(children.begin(), children.end());
    result = expression.GetExpressionType() == ExpressionType::CONJUNCTION_AND
                 ? "AND{" : "OR{";
    result += StringUtil::Join(children, ";") + "}";
    return true;
}

idx_t CountColumnBindingReferences(const Expression &expression,
                                   const ColumnBinding &binding) {
    idx_t count = 0;
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        expression.Cast<BoundColumnRefExpression>().binding == binding) {
        count++;
    }
    ExpressionIterator::EnumerateChildren(
        expression, [&](const Expression &child) {
            count += CountColumnBindingReferences(child, binding);
        });
    return count;
}

bool CanonicalMarkJoinInFilter(const LogicalFilter &filter,
                               const BaseColumnResolver &resolver,
                               string &result) {
    if (filter.children.size() != 1 ||
        filter.children[0]->type !=
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }
    auto &join = filter.children[0]->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::MARK || join.children.size() != 2 ||
        join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.children[1]->type != LogicalOperatorType::LOGICAL_CHUNK_GET) {
        return false;
    }
    auto &chunk = join.children[1]->Cast<LogicalColumnDataGet>();
    const ColumnBinding marker_binding(join.mark_index, 0);
    if (join.mark_index != chunk.table_index || filter.expressions.empty() ||
        filter.projection_map.empty() || chunk.chunk_types.size() != 1 ||
        !chunk.chunk_types[0].IsIntegral() || !chunk.collection ||
        chunk.collection->ColumnCount() != 1 || chunk.collection->Count() == 0) {
        return false;
    }

    idx_t marker_references = 0;
    bool direct_marker_filter = false;
    for (auto &expression : filter.expressions) {
        marker_references +=
            CountColumnBindingReferences(*expression, marker_binding);
        if (expression->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF &&
            expression->Cast<BoundColumnRefExpression>().depth == 0 &&
            expression->Cast<BoundColumnRefExpression>().binding ==
                marker_binding &&
            expression->return_type.id() == LogicalTypeId::BOOLEAN) {
            direct_marker_filter = true;
        }
    }
    if (!direct_marker_filter || marker_references != 1) {
        return false;
    }
    const auto child_bindings = join.GetColumnBindings();
    for (auto projected : filter.projection_map) {
        if (projected >= child_bindings.size() ||
            child_bindings[projected] == marker_binding) {
            return false;
        }
    }

    auto &condition = join.conditions[0];
    const Expression *base_expression = nullptr;
    const BoundColumnRefExpression *chunk_expression = nullptr;
    if (condition.right->GetExpressionClass() ==
            ExpressionClass::BOUND_COLUMN_REF &&
        condition.right->Cast<BoundColumnRefExpression>().depth == 0 &&
        condition.right->Cast<BoundColumnRefExpression>().binding ==
            ColumnBinding(chunk.table_index, 0)) {
        base_expression = condition.left.get();
        chunk_expression = &condition.right->Cast<BoundColumnRefExpression>();
    } else if (condition.left->GetExpressionClass() ==
                   ExpressionClass::BOUND_COLUMN_REF &&
               condition.left->Cast<BoundColumnRefExpression>().depth == 0 &&
               condition.left->Cast<BoundColumnRefExpression>().binding ==
                   ColumnBinding(chunk.table_index, 0)) {
        base_expression = condition.right.get();
        chunk_expression = &condition.left->Cast<BoundColumnRefExpression>();
    } else {
        return false;
    }
    if (!base_expression || !chunk_expression ||
        base_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        base_expression->return_type != chunk.chunk_types[0]) {
        return false;
    }
    BaseColumnIdentity identity;
    if (!resolver.ResolveExpression(*base_expression, identity) ||
        !identity.type.IsIntegral() || identity.type != chunk.chunk_types[0]) {
        return false;
    }

    auto rows = chunk.collection->GetRows();
    if (rows.size() != chunk.collection->Count()) {
        return false;
    }
    vector<string> children;
    children.reserve(rows.size());
    for (idx_t row = 0; row < rows.size(); row++) {
        auto constant = rows.GetValue(0, row);
        if (constant.IsNull()) {
            return false;
        }
        auto child = CanonicalColumnComparison(
            identity, ExpressionType::COMPARE_EQUAL, constant);
        if (child.empty()) {
            return false;
        }
        children.push_back(std::move(child));
    }
    std::sort(children.begin(), children.end());
    children.erase(std::unique(children.begin(), children.end()),
                   children.end());
    result = "OR{" + StringUtil::Join(children, ";") + "}";
    return true;
}

bool TryCaptureDirectInFilter(const BoundOperatorExpression &op, const BaseColumnResolver &resolver,
                              TqexSemanticFilterCapture &capture) {
    BaseColumnIdentity identity;
    if (op.children.size() < 2 || !resolver.ResolveExpression(*op.children[0], identity)) return false;
    for (idx_t index = 1; index < op.children.size(); index++) {
        if (!op.children[index]->IsFoldable()) return false;
    }
    AddFilterColumn(identity, capture.direct_filter_columns);
    return true;
}

bool TryCaptureDirectDistinctFilter(const BoundComparisonExpression &comparison,
                                    const BaseColumnResolver &resolver,
                                    TqexSemanticFilterCapture &capture) {
    const auto cmp = comparison.GetExpressionType();
    if (cmp != ExpressionType::COMPARE_DISTINCT_FROM &&
        cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) return false;
    BaseColumnIdentity dist_id;
    if ((comparison.right->IsFoldable() && resolver.ResolveExpression(*comparison.left, dist_id)) ||
        (comparison.left->IsFoldable() && resolver.ResolveExpression(*comparison.right, dist_id))) {
        AddFilterColumn(dist_id, capture.direct_filter_columns);
        return true;
    }
    return false;
}

void CaptureNestedWhitelistedFilters(
    ClientContext &context, const Expression &expression,
    const BaseColumnResolver &resolver, TqexSemanticFilterCapture &capture) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        (expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
         expression.GetExpressionType() == ExpressionType::COMPARE_NOT_IN)) {
        if (TryCaptureDirectInFilter(expression.Cast<BoundOperatorExpression>(),
                                     resolver, capture)) {
            return;
        }
        if (expression.GetExpressionType() == ExpressionType::COMPARE_IN) {
            string canonical;
            if (CanonicalSemanticFilter(context, expression, resolver, canonical) ||
                HasAmbiguousIntegralFilterConstant(expression, resolver)) {
                MarkIncompleteFilterCapture(expression, resolver, capture);
            }
        }
        return;
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        string canonical;
        if (expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR &&
            CanonicalSemanticFilter(context, expression, resolver, canonical)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
            return;
        }
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        for (auto &child : conjunction.children) {
            CaptureNestedWhitelistedFilters(context, *child, resolver, capture);
        }
        return;
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        TryCaptureDirectDistinctFilter(
            expression.Cast<BoundComparisonExpression>(), resolver, capture)) {
        return;
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        IsConstantFilterComparison(expression.GetExpressionType())) {
        auto &comparison = expression.Cast<BoundComparisonExpression>();
        BaseColumnIdentity left;
        BaseColumnIdentity right;
        const bool left_is_column =
            resolver.ResolveExpression(*comparison.left, left);
        const bool right_is_column =
            resolver.ResolveExpression(*comparison.right, right);
        if (left_is_column && right_is_column) return;
        if (left_is_column || right_is_column) {
            const Expression &other = left_is_column ? *comparison.right : *comparison.left;
            Value constant;
            if (TryGetStrictConstant(other, constant)) return;
            if (TryGetFoldableConstant(context, other, constant)) {
                CaptureExactSurvivalExpression(expression, resolver, capture);
                return;
            }
        }
    }
    if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
        MarkIncompleteFilterCapture(expression, resolver, capture);
    }
}

// A column binding can survive a window or limit even though a predicate cannot
// move across it. Only replay predicates along a proven path in the original plan.
bool CanReplayAtScan(const LogicalOperator &op, idx_t table_index) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET:
        return op.Cast<LogicalGet>().table_index == table_index;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
        auto &join = op.Cast<LogicalComparisonJoin>();
        if (join.join_type != JoinType::INNER || join.predicate) return false;
        for (auto &cond : join.conditions)
            if (cond.left->IsVolatile() || cond.right->IsVolatile() ||
                cond.left->CanThrow() || cond.right->CanThrow()) return false;
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        break;
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION:
        for (auto &expr : op.expressions)
            if (expr->IsVolatile() || expr->CanThrow()) return false;
        break;
    default:
        return false;
    }
    for (auto &child : op.children)
        if (CanReplayAtScan(*child, table_index)) return true;
    return false;
}

void CaptureFilterExpression(ClientContext &context, const Expression &expression,
                             const BaseColumnResolver &resolver, const LogicalOperator &input,
                             TqexSemanticFilterCapture &capture) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expression.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        for (auto &child : conjunction.children) {
            CaptureFilterExpression(context, *child, resolver, input, capture);
        }
        return;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            (expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
             expression.GetExpressionType() == ExpressionType::COMPARE_NOT_IN)) {
            if (TryCaptureDirectInFilter(expression.Cast<BoundOperatorExpression>(),
                                         resolver, capture)) {
                return;
            }
        }
        if (expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
            (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
             expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR)) {
            CaptureNestedWhitelistedFilters(context, expression, resolver, capture);
        } else if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
        }
        return;
    }

    auto &comparison = expression.Cast<BoundComparisonExpression>();
    if (TryCaptureDirectDistinctFilter(comparison, resolver, capture)) {
        return;
    }
    if (!IsConstantFilterComparison(comparison.GetExpressionType())) {
        if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
        }
        return;
    }
    Value constant;
    BaseColumnIdentity identity;
    auto comparison_type = comparison.GetExpressionType();
    if (!TryGetFoldableConstant(context, *comparison.right, constant) ||
        !resolver.ResolveExpression(*comparison.left, identity)) {
        if (!TryGetFoldableConstant(context, *comparison.left, constant) ||
            !resolver.ResolveExpression(*comparison.right, identity)) {
            if (HasAmbiguousIntegralFilterConstant(expression, resolver))
                MarkIncompleteFilterCapture(expression, resolver, capture);
            return;
        }
        comparison_type = FlipComparisonExpression(comparison_type);
    }
    // Match DuckDB's FilterCombiner::TryPushdownConstantFilter. Composite
    // predicates must stay expressions when the scan cannot compare their type.
    const auto physical = identity.type.InternalType();
    if (!(TypeIsNumeric(physical) || physical == PhysicalType::VARCHAR || physical == PhysicalType::BOOL) ||
        !CanReplayAtScan(input, identity.table_index)) {
        AddFilterColumn(identity, capture.direct_filter_columns);
        return;
    }
    Value normalized;
    try {
        normalized = constant.DefaultCastAs(identity.type, true);
    } catch (...) {
        MarkIncompleteFilterCapture(expression, resolver, capture);
        return;
    }
    TqexSemanticFilterSignature signature;
    signature.table_index = identity.table_index;
    signature.physical_column_id = identity.physical_column_id;
    signature.column_type = identity.type;
    signature.comparison = comparison_type;
    signature.constant = std::move(normalized);
    capture.signatures.push_back(std::move(signature));
}

TqexSemanticFilterCapture CaptureSemanticFilters(ClientContext &context,
                                                 LogicalOperator &plan) {
    TqexSemanticFilterCapture capture;
    capture.complete = true;
    if (!PlanContainsOperatorType(plan, LogicalOperatorType::LOGICAL_FILTER)) {
        return capture;
    }
    try {
        BaseColumnResolver resolver(plan);
        std::function<void(LogicalOperator &)> visit = [&](LogicalOperator &op) {
            if (op.type == LogicalOperatorType::LOGICAL_FILTER && op.children.size() == 1) {
                for (auto &expression : op.expressions) {
                    CaptureFilterExpression(context, *expression, resolver, *op.children[0], capture);
                }
            }
            for (auto &child : op.children) {
                visit(*child);
            }
        };
        visit(plan);
    } catch (...) {
        capture.complete = false;
        capture.signatures.clear();
        capture.passthrough_columns.clear();
        capture.passthrough_expressions.clear();
        capture.has_unresolved_ambiguity = true;
    }
    return capture;
}

bool IsInnerOrSemiJoin(JoinType type) {
    return type == JoinType::INNER || type == JoinType::SEMI;
}

void CollectEqualityJoinColumns(LogicalOperator &plan, const BaseColumnResolver &resolver,
                                vector<BaseColumnIdentity> &columns) {
    if (plan.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        auto &join = plan.Cast<LogicalComparisonJoin>();
        if (IsInnerOrSemiJoin(join.join_type)) {
            for (auto &condition : join.conditions) {
                if (condition.comparison != ExpressionType::COMPARE_EQUAL) {
                    continue;
                }
                BaseColumnIdentity left;
                BaseColumnIdentity right;
                if (!resolver.ResolveExpression(*condition.left, left) ||
                    !resolver.ResolveExpression(*condition.right, right) ||
                    !left.type.IsIntegral() || !right.type.IsIntegral()) {
                    continue;
                }
                columns.push_back(std::move(left));
                columns.push_back(std::move(right));
            }
        }
    }
    for (auto &child : plan.children) {
        CollectEqualityJoinColumns(*child, resolver, columns);
    }
}

bool ContainsBaseColumn(const vector<BaseColumnIdentity> &columns,
                        const BaseColumnIdentity &candidate) {
    for (auto &column : columns) {
        if (SameBaseColumn(column, candidate)) {
            return true;
        }
    }
    return false;
}

bool CaptureContainsPassthroughColumn(const TqexSemanticFilterCapture &capture,
                                      const BaseColumnIdentity &identity) {
    for (auto &column : capture.passthrough_columns) {
        if (column.table_index == identity.table_index &&
            column.physical_column_id == identity.physical_column_id) {
            return true;
        }
    }
    return false;
}

bool VerifyIncompleteSemanticFiltersSurvive(ClientContext &context,
                                            unique_ptr<LogicalOperator> &plan,
                                            const TqexSemanticFilterCapture &capture) {
    if (capture.complete) {
        return true;
    }
    if (capture.has_unresolved_ambiguity ||
        !capture.incomplete_allows_exact_survival ||
        capture.passthrough_expressions.empty()) {
        return false;
    }

    BaseColumnResolver resolver(*plan);
    bool bindings_match = true;
    vector<BaseColumnIdentity> resolved_columns;
    std::function<void(const Expression &)> validate_expression =
        [&](const Expression &expression) {
            if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                BaseColumnIdentity identity;
                if (!resolver.Resolve(expression.Cast<BoundColumnRefExpression>(), identity) ||
                    !CaptureContainsPassthroughColumn(capture, identity)) {
                    bindings_match = false;
                    return;
                }
                if (!ContainsBaseColumn(resolved_columns, identity)) {
                    resolved_columns.push_back(std::move(identity));
                }
                return;
            }
            ExpressionIterator::EnumerateChildren(
                expression, [&](const Expression &child) {
                    validate_expression(child);
                });
        };
    for (auto &captured : capture.passthrough_expressions) {
        validate_expression(*captured);
        if (!bindings_match) {
            return false;
        }
    }
    for (auto &expected : capture.passthrough_columns) {
        BaseColumnIdentity identity {expected.table_index,
                                     expected.physical_column_id,
                                     expected.column_type};
        if (!ContainsBaseColumn(resolved_columns, identity)) {
            return false;
        }
    }

    vector<string> surviving_signatures;
    std::function<void(const Expression &)> collect_expression_signatures =
        [&](const Expression &expression) {
            string signature;
            if (CanonicalSemanticFilter(context, expression, resolver,
                                        signature)) {
                surviving_signatures.push_back(std::move(signature));
            }
            ExpressionIterator::EnumerateChildren(
                expression, [&](const Expression &child) {
                    collect_expression_signatures(child);
                });
        };
    std::function<void(LogicalOperator &)> collect_surviving =
        [&](LogicalOperator &op) {
            if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
                for (auto &expression : op.expressions) {
                    collect_expression_signatures(*expression);
                }
                string mark_join_in_signature;
                if (CanonicalMarkJoinInFilter(op.Cast<LogicalFilter>(), resolver,
                                              mark_join_in_signature)) {
                    surviving_signatures.push_back(
                        std::move(mark_join_in_signature));
                }
            }
            for (auto &child : op.children) {
                collect_surviving(*child);
            }
        };
    collect_surviving(*plan);
    for (auto &expression : capture.passthrough_expressions) {
        string captured_signature;
        if (!CanonicalSemanticFilter(context, *expression, resolver,
                                     captured_signature)) {
            return false;
        }
        if (std::find(surviving_signatures.begin(), surviving_signatures.end(), captured_signature) ==
            surviving_signatures.end()) {
            return false;
        }
    }
    return true;
}

bool HasSemanticFilterOnColumn(const TqexSemanticFilterCapture &capture,
                               const BaseColumnIdentity &candidate) {
    for (auto &signature : capture.signatures) {
        if (signature.table_index == candidate.table_index &&
            signature.physical_column_id == candidate.physical_column_id) {
            return true;
        }
    }
    for (auto &c : capture.direct_filter_columns) {
        if (c.table_index == candidate.table_index && c.physical_column_id == candidate.physical_column_id) return true;
    }
    return CaptureContainsPassthroughColumn(capture, candidate);
}

bool ConstantMatchesSignature(const ConstantFilter &filter,
                              const TqexSemanticFilterSignature &signature) {
    if (filter.comparison_type != signature.comparison || filter.constant.IsNull()) {
        return false;
    }
    Value normalized;
    try {
        normalized = filter.constant.DefaultCastAs(signature.column_type);
    } catch (...) {
        return false;
    }
    return normalized.type() == signature.constant.type() &&
           normalized == signature.constant;
}

bool PromoteSemanticFilter(unique_ptr<TableFilter> &filter,
                           const TqexSemanticFilterSignature &signature) {
    if (!filter) {
        return false;
    }
    if (filter->filter_type == TableFilterType::CONSTANT_COMPARISON) {
        return ConstantMatchesSignature(filter->Cast<ConstantFilter>(), signature);
    }
    if (filter->filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter->Cast<ConjunctionAndFilter>();
        bool found = false;
        for (auto &child : conjunction.child_filters) {
            found = PromoteSemanticFilter(child, signature) || found;
        }
        return found;
    }
    if (filter->filter_type != TableFilterType::OPTIONAL_FILTER) {
        return false;
    }
    auto &optional = filter->Cast<OptionalFilter>();
    if (!optional.child_filter ||
        optional.child_filter->filter_type !=
            TableFilterType::CONSTANT_COMPARISON ||
        !ConstantMatchesSignature(
            optional.child_filter->Cast<ConstantFilter>(), signature)) {
        return false;
    }
    filter = std::move(optional.child_filter);
    return true;
}

void PreserveSemanticFilters(LogicalOperator &op, const TqexSemanticFilterCapture &capture) {
    if (capture.signatures.empty()) return;
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        const auto &ids = get.GetColumnIds();
        for (auto &signature : capture.signatures) {
            if (signature.table_index != get.table_index || !get.function.filter_pushdown) continue;
            const ColumnIndex column(signature.physical_column_id);
            // Rewrites may prune a column or replace the scan after capture.
            if (std::find(ids.begin(), ids.end(), column) == ids.end() ||
                get.GetColumnType(column) != signature.column_type ||
                (get.function.supports_pushdown_type &&
                 !get.function.supports_pushdown_type(signature.column_type))) continue;
            auto entry = get.table_filters.filters.find(signature.physical_column_id);
            if (entry != get.table_filters.filters.end() && PromoteSemanticFilter(entry->second, signature))
                continue;
            get.table_filters.PushFilter(column, make_uniq<ConstantFilter>(
                signature.comparison, signature.constant.Copy()));
        }
    }
    for (auto &child : op.children) PreserveSemanticFilters(*child, capture);
}

void MarkDerivedJoinRangeFilter(unique_ptr<TableFilter> &filter,
                                const BaseColumnIdentity &column,
                                const vector<BaseColumnIdentity> &join_columns,
                                const TqexSemanticFilterCapture &capture) {
    if (!filter || filter->filter_type == TableFilterType::OPTIONAL_FILTER) {
        return;
    }
    if (filter->filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter->Cast<ConjunctionAndFilter>();
        for (auto &child : conjunction.child_filters) {
            MarkDerivedJoinRangeFilter(child, column, join_columns, capture);
        }
        return;
    }
    if (filter->filter_type != TableFilterType::CONSTANT_COMPARISON ||
        !column.type.IsIntegral() || !ContainsBaseColumn(join_columns, column) ||
        HasSemanticFilterOnColumn(capture, column)) {
        return;
    }
    auto &constant = filter->Cast<ConstantFilter>();
    if ((constant.comparison_type != ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
         constant.comparison_type != ExpressionType::COMPARE_LESSTHANOREQUALTO) ||
        constant.constant.IsNull() || !constant.constant.type().IsIntegral()) {
        return;
    }
    filter = make_uniq<OptionalFilter>(std::move(filter));
}

void MarkOptimizerDerivedJoinRangeFilters(LogicalOperator &plan,
                                          const TqexSemanticFilterCapture &capture) {
    if (!capture.complete ||
        !PlanContainsOperatorType(plan, LogicalOperatorType::LOGICAL_COMPARISON_JOIN)) {
        return;
    }
    BaseColumnResolver resolver(plan);
    vector<BaseColumnIdentity> join_columns;
    CollectEqualityJoinColumns(plan, resolver, join_columns);
    if (join_columns.empty()) {
        return;
    }
    std::function<void(LogicalOperator &)> visit = [&](LogicalOperator &op) {
        if (op.type == LogicalOperatorType::LOGICAL_GET) {
            auto &get = op.Cast<LogicalGet>();
            for (auto &entry : get.table_filters.filters) {
                const ColumnIndex column_id(entry.first);
                if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
                    continue;
                }
                BaseColumnIdentity column {get.table_index, entry.first,
                                           get.GetColumnType(column_id)};
                MarkDerivedJoinRangeFilter(entry.second, column, join_columns, capture);
            }
        }
        for (auto &child : op.children) {
            visit(*child);
        }
    };
    visit(plan);
}

bool ExpressionContainsStatusFunction(const Expression &expr) {
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.name == TQEX_WARMUP_RUNTIME_FUNCTION) {
            return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExpressionContainsStatusFunction(child)) {
            found = true;
        }
    });
    return found;
}

bool PlanContainsStatusFunction(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_EXECUTE) {
        auto &execute = op.Cast<LogicalExecute>();
        if (execute.prepared && execute.prepared->physical_plan &&
            PhysicalPlanContainsStatusFunction(execute.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        if (get.function.name == TQEX_STATUS_FUNCTION ||
            get.function.name == TQEX_STORAGE_STATS_FUNCTION ||
            get.function.name == TENZZA_PIN_FUNCTION ||
            get.function.name == TENZZA_UNPIN_FUNCTION ||
            get.function.name == TQEX_WRITE_TZDB_FUNCTION ||
            get.function.name == TQEX_APPEND_TZDB_FUNCTION ||
            get.function.name == TQEX_TZDB_INFO_FUNCTION ||
            get.function.name == TQEX_SCAN_TZDB_FUNCTION) {
            return true;
        }
    }
    for (size_t i = 0; i < op.expressions.size(); ++i) {
        if (op.expressions[i] && ExpressionContainsStatusFunction(*op.expressions[i])) {
            return true;
        }
    }
    for (auto &child : op.children) {
        if (PlanContainsStatusFunction(*child)) {
            return true;
        }
    }
    return false;
}

bool PhysicalPlanContainsStatusFunction(const PhysicalOperator &op) {
    if (op.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan &&
            PhysicalPlanContainsStatusFunction(prepare.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        auto &execute = op.Cast<PhysicalExecute>();
        if (PhysicalPlanContainsStatusFunction(execute.plan)) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::TABLE_SCAN) {
        auto &scan = op.Cast<PhysicalTableScan>();
        if (scan.function.name == TQEX_STATUS_FUNCTION ||
            scan.function.name == TQEX_STORAGE_STATS_FUNCTION ||
            scan.function.name == TENZZA_PIN_FUNCTION ||
            scan.function.name == TENZZA_UNPIN_FUNCTION ||
            scan.function.name == TQEX_WRITE_TZDB_FUNCTION ||
            scan.function.name == TQEX_APPEND_TZDB_FUNCTION ||
            scan.function.name == TQEX_TZDB_INFO_FUNCTION ||
            (scan.function.name == TQEX_SCAN_TZDB_FUNCTION &&
             !IsCompanionFallbackTzdbBindData(scan.bind_data.get()))) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::PROJECTION) {
        const auto &proj = op.Cast<PhysicalProjection>();
        for (size_t i = 0; i < proj.select_list.size(); ++i) {
            if (proj.select_list[i] && ExpressionContainsStatusFunction(*proj.select_list[i])) {
                return true;
            }
        }
    }
    for (auto &child : op.GetChildren()) {
        if (PhysicalPlanContainsStatusFunction(child.get())) {
            return true;
        }
    }
    return false;
}

std::atomic<bool> g_any_hook_status_observed(false);

std::mutex &HookStatusObservedMutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_set<const TqexClientContextState *> &HookStatusObservedStates() {
    static std::unordered_set<const TqexClientContextState *> states;
    return states;
}

void MarkHookStatusObserved(const TqexClientContextState *state_ptr) {
    if (!state_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(HookStatusObservedMutex());
    HookStatusObservedStates().insert(state_ptr);
    g_any_hook_status_observed.store(true, std::memory_order_release);
}

bool HasObservedHookStatus(const TqexClientContextState *state_ptr) {
    if (!state_ptr || !g_any_hook_status_observed.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(HookStatusObservedMutex());
    return HookStatusObservedStates().find(state_ptr) != HookStatusObservedStates().end();
}

bool IsTruthyHookEnv(const char *raw) {
    if (!raw || !raw[0]) {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string low = StringUtil::Lower(string(raw));
    return low == "true" || low == "yes" || low == "on";
}

bool PlanJsonCaptureEnvEnabled() {
    return IsTruthyHookEnv(std::getenv("TQEX_CAPTURE_PLAN_JSON")) ||
           IsTruthyHookEnv(std::getenv("TENZZA_TRACE_STATUS")) ||
           IsTruthyHookEnv(std::getenv("BENCH_TQEX_TRACE_STATUS")) ||
           IsTruthyHookEnv(std::getenv("TQEX_TRACE_STATUS"));
}

bool PhysicalPlanContainsHookStatusCall(const PhysicalOperator &op);

bool PlanContainsHookStatusCall(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_EXECUTE) {
        auto &execute = op.Cast<LogicalExecute>();
        if (execute.prepared && execute.prepared->physical_plan &&
            PhysicalPlanContainsHookStatusCall(execute.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_GET &&
        op.Cast<LogicalGet>().function.name == TQEX_STATUS_FUNCTION) {
        return true;
    }
    for (const auto &child : op.children) {
        if (child && PlanContainsHookStatusCall(*child)) {
            return true;
        }
    }
    return false;
}

bool PhysicalPlanContainsHookStatusCall(const PhysicalOperator &op) {
    if (op.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan &&
            PhysicalPlanContainsHookStatusCall(prepare.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PhysicalPlanContainsHookStatusCall(op.Cast<PhysicalExecute>().plan);
    }
    if (op.type == PhysicalOperatorType::TABLE_SCAN &&
        op.Cast<PhysicalTableScan>().function.name == TQEX_STATUS_FUNCTION) {
        return true;
    }
    for (const auto &child : op.GetChildren()) {
        if (PhysicalPlanContainsHookStatusCall(child.get())) {
            return true;
        }
    }
    return false;
}

bool ShouldCapturePlanJson(const LogicalOperator &active_plan, bool is_explain,
                           const TqexClientContextState *state_ptr) {
    return is_explain || active_plan.type == LogicalOperatorType::LOGICAL_PREPARE ||
           PlanJsonCaptureEnvEnabled() || HasObservedHookStatus(state_ptr);
}

bool CanBeCleanStorageMetadataOnlyShape(const LogicalOperator &op) {
    const LogicalOperator *root = &op;
    if (root->type == LogicalOperatorType::LOGICAL_PREPARE && root->children.size() == 1 &&
        root->children[0]) {
        root = root->children[0].get();
    }
    if (root->type == LogicalOperatorType::LOGICAL_EMPTY_RESULT) {
        return true;
    }
    if (root->type == LogicalOperatorType::LOGICAL_PROJECTION && root->children.size() == 1 &&
        root->children[0]) {
        const LogicalOperatorType ct = root->children[0]->type;
        if (ct == LogicalOperatorType::LOGICAL_DUMMY_SCAN ||
            ct == LogicalOperatorType::LOGICAL_EXPRESSION_GET) {
            return true;
        }
        if (ct == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            return root->children[0]->Cast<LogicalAggregate>().groups.empty();
        }
    }
    return false;
}

bool IsGpuUngroupedFixedAggType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ;
}

bool ShouldPreferGpuUngroupedFixedAgg(ClientContext &context, const NativePlan &plan) {
    const char *cpu_env = std::getenv("TQEX_TZDB_CPU_FAST_PATH");
    if (cpu_env && std::strcmp(cpu_env, "force") == 0) {
        return false;
    }
    const char *force_env = std::getenv("TQEX_CPU_EXEC_FORCE");
    if (force_env && force_env[0] == '1' && force_env[1] == '\0') {
        return false;
    }
    if (!NativeAggregateBackend::HasFastGpuDeviceNode() || !TqexGpuStoreEnabled()) {
        return false;
    }
    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        return false;
    }
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") {
        return false;
    }
    // Route unfiltered full-table fixed value aggregates over large tables (>= 1M rows) to GPU A0
    // so hot runs stay resident on GPU instead of repeating CPU .tzdb decodes, while keeping
    // small tables (< 1M rows) and filtered pure COUNT(*) on the zero-GPU-load CPU fast path.
    if (!plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        (plan.scan->table_filters && !plan.scan->table_filters->filters.empty()) ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    bool has_value_agg = false;
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        has_value_agg = !plan.linear_aggregate_specs.empty();
    } else {
        for (size_t i = 0u; i < plan.aggregates.size(); ++i) {
            const auto &agg = plan.aggregates[i];
            if (agg.string_distinct || agg.decimal_product_sum) {
                return false;
            }
            const int32_t k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                continue;
            }
            if (k != TQEX_AGGREGATE_KIND_SUM && k != TQEX_AGGREGATE_KIND_AVG &&
                k != TQEX_AGGREGATE_KIND_MIN && k != TQEX_AGGREGATE_KIND_MAX &&
                k != TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                return false;
            }
            if (agg.backend_spec.input_index < 0 ||
                static_cast<idx_t>(agg.backend_spec.input_index) >=
                    plan.scan->output_types.size() ||
                !IsGpuUngroupedFixedAggType(
                    plan.scan->output_types[agg.backend_spec.input_index])) {
                return false;
            }
            has_value_agg = true;
        }
    }
    if (!has_value_agg) {
        return false;
    }
    auto &tbl = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!tbl.IsDuckTable()) {
        return false;
    }
    std::shared_ptr<TzdbTableHandle> tz =
        FindTzdbForDuckTable(context, tbl.Cast<DuckTableEntry>());
    return tz && tz->total_rows() >= 1000000ULL;
}

unique_ptr<NodeStatistics> TzdbShellScanCardinality(ClientContext &context,
                                                    const FunctionData *bind_data_p) {
    if (bind_data_p) {
        auto &tbl = bind_data_p->Cast<TableScanBindData>().table;
        if (tbl.IsDuckTable()) {
            auto &dt = tbl.Cast<DuckTableEntry>();
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, dt)) {
                const idx_t rows = static_cast<idx_t>(tz->total_rows());
                return make_uniq<NodeStatistics>(rows, rows);
            }
        }
    }
    return make_uniq<NodeStatistics>();
}

void SanitizeTzdbShellScanStatistics(ClientContext &ctx, LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        if (get.function.name == "seq_scan" && get.bind_data) {
            auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                auto &dt = tbl.Cast<DuckTableEntry>();
                if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                    // Replace 0-row DuckDB catalog shell statistics with real `.tzdb`
                    // ZoneMap statistics so StatisticsPropagator & CompressedMaterialization
                    // optimize accurately instead of pruning on the empty shell.
                    get.function.statistics =
                        [](ClientContext &context, const FunctionData *bind_data_p,
                           column_t column_index) -> unique_ptr<BaseStatistics> {
                        if (!bind_data_p) {
                            return nullptr;
                        }
                        auto &t = bind_data_p->Cast<TableScanBindData>().table;
                        if (!t.IsDuckTable()) {
                            return nullptr;
                        }
                        auto &d = t.Cast<DuckTableEntry>();
                        std::shared_ptr<TzdbTableHandle> h = FindTzdbForDuckTable(context, d);
                        if (!h || column_index == COLUMN_IDENTIFIER_ROW_ID ||
                            column_index == COLUMN_IDENTIFIER_EMPTY ||
                            column_index >= h->num_cols()) {
                            return nullptr;
                        }
                        return BuildTzdbColumnStatistics(*h, static_cast<uint32_t>(column_index));
                    };
                    get.function.cardinality = TzdbShellScanCardinality;
                    get.estimated_cardinality = static_cast<idx_t>(tz->total_rows());
                    get.has_estimated_cardinality = true;
                }
            }
        }
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            SanitizeTzdbShellScanStatistics(ctx, *op.children[i]);
        }
    }
}

void CapturePreOptimizedSemanticFilters(OptimizerExtensionInput &input,
                                        unique_ptr<LogicalOperator> &plan) {
    tqex::NativePhaseScope phase_scope("hook_pre_optimize");
    if (!plan) {
        return;
    }
    LogicalOperator &target =
        (plan->type == LogicalOperatorType::LOGICAL_EXPLAIN &&
         plan->children.size() == 1 && plan->children[0])
            ? *plan->children[0]
            : *plan;
    if (target.type != LogicalOperatorType::LOGICAL_DELETE &&
        target.type != LogicalOperatorType::LOGICAL_UPDATE) {
        // Always sanitize 0-row DuckDB shell stats before StatisticsPropagator /
        // CompressedMaterialization whenever a companion .tzdb file is bound, matching
        // RewriteRemainingTzdbScans in CaptureOptimizedPlan even when tqex_enabled=false
        // (e.g., child DuckDB cursors or CPU-only fallback connections).
        SanitizeTzdbShellScanStatistics(input.context, target);
    }
    if (!TqexHookEnabledForConnection(input.context)) {
        return;
    }
    auto state = GetOrCreateTqexState(input.context);
    if (state->IsInternalPlanningActive()) {
        return;
    }
    const auto epoch = state->BeginOptimizerPlanning();
    if (GetTqexExecutionMode(input.context) == TqexExecutionMode::DUCKDB ||
        PlanContainsStatusFunction(target)) {
        if (PlanContainsHookStatusCall(target)) {
            MarkHookStatusObserved(state.get());
        }
        state->AbandonOptimizerPlanning(epoch);
        return;
    }
    if (!state->CaptureSemanticFilters(
            epoch, CaptureSemanticFilters(input.context, target))) {
        state->AbandonOptimizerPlanning(epoch);
    }
}

void RewriteRemainingTzdbScans(ClientContext &ctx, unique_ptr<LogicalOperator> &op) {
    if (!op) {
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_DELETE ||
        op->type == LogicalOperatorType::LOGICAL_UPDATE) {
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op->Cast<LogicalGet>();
        if (get.function.name == "seq_scan" && get.bind_data) {
            auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                auto &dt = tbl.Cast<DuckTableEntry>();
                if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                    get.function = MakeTzdbScanTableFunction(!get.projection_ids.empty());
                    get.bind_data = MakeTzdbScanBindData(tz);
                    get.estimated_cardinality = static_cast<idx_t>(tz->total_rows());
                    get.has_estimated_cardinality = true;
                }
            }
        }
    }
    for (size_t i = 0; i < op->children.size(); ++i) {
        RewriteRemainingTzdbScans(ctx, op->children[i]);
    }
}

bool TryParseValidGpuDeviceId(const string &norm_device, int32_t &dev_id_out) {
    dev_id_out = 0;
    if (norm_device == "cpu") {
        return false;
    }
    if (norm_device == "auto") {
        int count = 0;
        const auto &api = GetNativeAnalyticalApi();
        if (!api.device_count || api.device_count(&count) != 0 || count <= 0) {
            return false;
        }
        dev_id_out = 0;
        return true;
    }
    const size_t colon = norm_device.find(':');
    if (colon == string::npos || colon + 1 >= norm_device.size()) {
        return false;
    }
    char *end = nullptr;
    const long parsed = std::strtol(norm_device.c_str() + colon + 1, &end, 10);
    if (!end || *end != '\0' || parsed < 0 || parsed > 1024) {
        return false;
    }
    int count = 0;
    const auto &api = GetNativeAnalyticalApi();
    if (!api.device_count || api.device_count(&count) != 0 || parsed >= count) {
        return false;
    }
    dev_id_out = static_cast<int32_t>(parsed);
    return true;
}

KernelRegistry &EnsureAllKernelVariantsRegisteredOnce() {
    KernelRegistry &registry = KernelRegistry::Instance();
    static const bool registered = [&]() {
        registry.EnsureBuiltinRegistered();
        RegisterStringExprEngineVariants();
        EnsureWave4KernelVariantsRegistered(registry);
        return true;
    }();
    (void)registered;
    return registry;
}

void CaptureOptimizedPlan(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
    tqex::NativePhaseScope phase_scope("hook_optimize");
    if (plan && PlanContainsDml(*plan)) {
        HandleDmlOrDdlCacheBarrier(input.context, plan.get(), StatementType::INSERT_STATEMENT);
    }
    const bool is_explain = plan && plan->type == LogicalOperatorType::LOGICAL_EXPLAIN &&
                            plan->children.size() == 1 && plan->children[0];
    unique_ptr<LogicalOperator> &active_plan = is_explain ? plan->children[0] : plan;
    struct TzdbFallbackRewriteGuard {
        ClientContext &ctx;
        unique_ptr<LogicalOperator> &root;
        ~TzdbFallbackRewriteGuard() {
            if (root) {
                RewriteRemainingTzdbScans(ctx, root);
            }
        }
    } tzdb_rewrite_guard{input.context, active_plan};

    if (!TqexHookEnabledForConnection(input.context)) {
        return;
    }
    auto state = GetOrCreateTqexState(input.context);
    if (state->IsInternalPlanningActive()) {
        return;
    }
    const auto exec_mode = GetTqexExecutionMode(input.context);
    if (exec_mode == TqexExecutionMode::DUCKDB ||
        active_plan->type == LogicalOperatorType::LOGICAL_SET ||
        active_plan->type == LogicalOperatorType::LOGICAL_RESET ||
        active_plan->type == LogicalOperatorType::LOGICAL_PRAGMA ||
        active_plan->type == LogicalOperatorType::LOGICAL_TRANSACTION ||
        PlanContainsStatusFunction(*active_plan)) {
        if (PlanContainsHookStatusCall(*active_plan)) {
            MarkHookStatusObserved(state.get());
        }
        state->InvalidateOptimizerPlanning();
        return;
    }
    TqexOptimizerEpoch epoch;
    TqexSemanticFilterCapture semantic_filters;
    if (!state->TakeSemanticFiltersForPost(epoch, semantic_filters)) {
        state->InvalidateOptimizerPlanning();
        return;
    }

    KernelRegistry &registry = EnsureAllKernelVariantsRegisteredOnce();

    const string norm_device = NormalizeTqexDevice(GetTqexDevice(input.context));
    int32_t gpu_dev_id = 0;
    bool fast_gpu_checked = false;
    bool fast_gpu_cached = false;
    auto get_fast_gpu_ready = [&]() -> bool {
        if (!fast_gpu_checked) {
            fast_gpu_checked = true;
            fast_gpu_cached = (norm_device != "cpu") && IsFastOnlyGpuRuntimeReady() &&
                              ((norm_device == "auto")
                                   ? (gpu_dev_id = 0, true)
                                   : TryParseValidGpuDeviceId(norm_device, gpu_dev_id));
        }
        return fast_gpu_cached;
    };
    const bool require_native = IsTqexRequired(input.context);
    const auto fusion_policy = GetTqexFusionPolicy(input.context);
    const std::string forced_variant = KernelSelector::ActiveForcedVariantEnv();
    const bool cpu_device = (norm_device == "cpu");
    const bool has_libtorch_override =
        std::getenv("TQEX_LIBTORCH_LIBRARY") && std::getenv("TQEX_LIBTORCH_LIBRARY")[0];
    const bool legacy_scans_opt_in =
        std::getenv("TQEX_LEGACY_SCANS") && std::getenv("TQEX_LEGACY_SCANS")[0] == '1' &&
        std::getenv("TQEX_LEGACY_SCANS")[1] == '\0';
    const bool use_legacy_native_path =
        cpu_device || has_libtorch_override || legacy_scans_opt_in;

    bool forced_unknown = false;
    if (!forced_variant.empty()) {
        PhysicalKernelDescriptor forced_desc;
        if (!registry.FindById(forced_variant, forced_desc)) {
            forced_unknown = true;
        }
    }

    bool whole_query_claimed = false;
    bool provenance_rejected = false;
    if (!is_explain) {
        try {
            PreserveSemanticFilters(*active_plan, semantic_filters);
            if (use_legacy_native_path && !VerifyIncompleteSemanticFiltersSurvive(
                    input.context, active_plan, semantic_filters)) {
                NativePlanCandidate candidate;
                candidate.decision = TqexSupportDecision(
                    false, TqexSupportCode::UNSUPPORTED_EXPRESSION,
                    "optimizer provenance cannot safely preserve an ambiguous integral predicate");
                const bool force_fail_closed =
                    require_native || exec_mode != TqexExecutionMode::AUTO;
                state->CaptureNativeCandidate(epoch, std::move(candidate), force_fail_closed);
                provenance_rejected = true;
            } else {
                if (semantic_filters.complete) {
                    MarkOptimizerDerivedJoinRangeFilters(*active_plan, semantic_filters);
                }
                if (use_legacy_native_path) {
                    auto candidate = LowerTqexPlan(*active_plan);
                    bool can_use_native_plan =
                        static_cast<bool>(candidate.plan) && candidate.decision.supported;
                    if (can_use_native_plan && forced_variant.empty() &&
                        IsCleanStorageMetadataOnlyPlan(input.context, *candidate.plan)) {
                        if (candidate.plan->kind != NativePlanKind::CONSTANT_ROW &&
                            candidate.plan->kind != NativePlanKind::EMPTY_RESULT) {
                            candidate.plan->storage_metadata_only = true;
                        }
                    } else if (can_use_native_plan && !cpu_device && !has_libtorch_override) {
                        can_use_native_plan = false;
                        candidate.plan.reset();
                    }
                    whole_query_claimed = can_use_native_plan;
                    state->CaptureNativeCandidate(epoch, std::move(candidate));
                } else if (!forced_unknown && forced_variant.empty()) {
                    // Strictly general, zero-shape-matcher pre-checks BEFORE FragmentPushdown::Run:
                    // 1) Unfiltered storage-metadata COUNT(*)/MIN/MAX, CONSTANT_ROW, EMPTY_RESULT.
                    // 2) Cold-process (before GPU init) cost-based compressed-domain CPU execution
                    //    for small/ZoneMap-pruned .tzdb queries in mode="auto" (!require_native),
                    //    avoiding CUDA/HIP driver load on tiny queries.
                    const bool gpu_ready_now = NativeAggregateBackend::IsFastScanReadyNow();
                    if (!gpu_ready_now || CanBeCleanStorageMetadataOnlyShape(*active_plan)) {
                        auto candidate = LowerTqexPlan(*active_plan);
                        if (candidate.plan && candidate.decision.supported) {
                            if (IsCleanStorageMetadataOnlyPlan(input.context, *candidate.plan)) {
                                if (candidate.plan->kind != NativePlanKind::CONSTANT_ROW &&
                                    candidate.plan->kind != NativePlanKind::EMPTY_RESULT) {
                                    candidate.plan->storage_metadata_only = true;
                                }
                                whole_query_claimed = true;
                                state->CaptureNativeCandidate(epoch, std::move(candidate));
                            } else if (!gpu_ready_now && semantic_filters.complete &&
                                       exec_mode == TqexExecutionMode::AUTO && !require_native &&
                                       !ShouldPreferGpuUngroupedFixedAgg(input.context,
                                                                         *candidate.plan) &&
                                       IsSmallTzdbCpuPlanEligible(input.context, *candidate.plan,
                                                                  exec_mode)) {
                                candidate.plan->cpu_small_tzdb_eligible = true;
                                whole_query_claimed = true;
                                state->CaptureNativeCandidate(epoch, std::move(candidate));
                            }
                        }
                    }
                }
            }
        } catch (const std::exception &exception) {
            if (use_legacy_native_path) {
                NativePlanCandidate candidate;
                candidate.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                    "native lowering raised an exception: " + string(exception.what()));
                state->CaptureNativeCandidate(epoch, std::move(candidate));
            }
        } catch (...) {
            if (use_legacy_native_path) {
                NativePlanCandidate candidate;
                candidate.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                    "native lowering raised a non-standard exception");
                state->CaptureNativeCandidate(epoch, std::move(candidate));
            }
        }
    }

    if (ShouldCapturePlanJson(*active_plan, is_explain, state.get())) {
        state->CapturePlan(*active_plan);
    }

    if (whole_query_claimed || provenance_rejected || forced_unknown) {
        return;
    }

    if (!get_fast_gpu_ready()) {
        if (!is_explain) {
            if (exec_mode == TqexExecutionMode::TQEX_GPU) {
                NativePlanCandidate unavailable;
                unavailable.decision = TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "requested GPU device is unavailable (" + norm_device + ")");
                state->CaptureNativeCandidate(epoch, std::move(unavailable));
            } else if (!use_legacy_native_path) {
                try {
                    if (VerifyIncompleteSemanticFiltersSurvive(input.context, active_plan, semantic_filters)) {
                        auto candidate = LowerTqexPlan(*active_plan);
                        state->CaptureNativeCandidate(epoch, std::move(candidate));
                    }
                } catch (...) {}
            }
        }
        return;
    }

    FragmentPushdownOptions frag_opts;
    frag_opts.mode = exec_mode;
    frag_opts.require_native = require_native;
    frag_opts.device = norm_device;
    frag_opts.fusion_policy = fusion_policy;
    frag_opts.allow_leaf_source = true;
    frag_opts.allow_streaming_operator = false;
    frag_opts.prepare_bridged_native_plan = false;
    frag_opts.leaf_min_rows = FragmentPushdown::LeafMinRowsFromEnv();
    frag_opts.allow_tcr_gpu_executor = true;
    frag_opts.prefer_resident_multi_agg_only = true;
    frag_opts.gpu_device_id = gpu_dev_id;
    frag_opts.forced_variant = forced_variant;

    unique_ptr<LogicalOperator> &frag_target =
        (active_plan->type == LogicalOperatorType::LOGICAL_PREPARE &&
         active_plan->children.size() == 1 && active_plan->children[0])
            ? active_plan->children[0]
            : active_plan;

    // Route ALL GPU analytical queries through ONE unified compositional executor
    // (FragmentPushdown::Run -> TcrFragmentExecutor whole-query execution, with automatic
    // mixed-mode subtree pushdown fallback in mode="auto" when an outer op is unsupported).
    FragmentPushdownResult frag_res =
        FragmentPushdown::Run(input.context, frag_target, frag_opts, state);

    if (!frag_res.pushed_down && !is_explain) {
        NativePlanCandidate rejected;
        rejected.decision = frag_res.decision;
        state->CaptureNativeCandidate(epoch, std::move(rejected));
    }
}

} // namespace

RebindQueryInfo TqexClientContextState::GuardPreparedPolicy(ClientContext &context,
    PreparedStatementData &prepared, RebindQueryInfo current_rebind) {
    if (!prepared.physical_plan) return current_rebind;
    vector<const PhysicalTqexExecution *> owners;
    CollectPreparedNativeOwners(prepared.physical_plan->Root(), owners);
    if (owners.empty() &&
        PhysicalPlanContainsGpuFragment(prepared.physical_plan->Root())) {
        if (GetTqexExecutionMode(context) == TqexExecutionMode::DUCKDB ||
            !TqexHookEnabledForConnection(context)) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
        return current_rebind;
    }
    for (const auto *owner : owners) {
        uint64_t policy_epoch;
        {
            lock_guard<mutex> guard(state_lock);
            policy_epoch = prepared_policy_epoch;
            // Immediate ordinary SQL and the second callback for a validated
            // EXECUTE reuse the proof only for this exact owner and query.
            if (current_rebind == RebindQueryInfo::DO_NOT_REBIND &&
                prepared_policy_proof.Matches(current_query_epoch, owner->PreparedOwnerGeneration(), policy_epoch) &&
                owner->PreparedPolicyEpoch() == policy_epoch) continue;
        }
        // Never leave an old TQEX root executable after the user selects DuckDB,
        // even though the normal TQEX preparation hook now returns early.
        if (GetTqexExecutionMode(context) == TqexExecutionMode::DUCKDB) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
        if (current_rebind == RebindQueryInfo::ATTEMPT_TO_REBIND || !TqexHookEnabledForConnection(context) ||
            owner->PreparedPolicyEpoch() != policy_epoch || owner->PreparedPolicyFingerprint().empty() ||
            owner->PreparedPolicyFingerprint() != PreparedPolicyFingerprint(context)) {
            // Native LOGICAL_EXECUTE re-handoff is not implemented yet. Reject
            // before execution rather than silently rebinding to DuckDB.
            const string error = "PREPARED_POLICY_CHANGED: native prepared statement must be prepared again";
            RecordNativeError(error);
            throw InvalidInputException(error);
        }
        {
            lock_guard<mutex> guard(state_lock);
            prepared_policy_proof = TqexPreparedPolicyProof(current_query_epoch, owner->PreparedOwnerGeneration(), policy_epoch);
        }
    }
    return current_rebind;
}

RebindQueryInfo TqexClientContextState::OnRebindPreparedStatement(ClientContext &context,
    BindPreparedStatementCallbackInfo &info, RebindQueryInfo current_rebind) {
    return GuardPreparedPolicy(context, info.prepared_statement, current_rebind);
}

RebindQueryInfo TqexClientContextState::OnExecutePrepared(ClientContext &context,
    PreparedStatementCallbackInfo &info, RebindQueryInfo current_rebind) {
    if (info.prepared_statement.physical_plan) {
        HandlePreparedDmlCacheBarrier(context, info.prepared_statement.physical_plan->Root(),
                                      info.prepared_statement.statement_type);
    }
    const auto rebind = GuardPreparedPolicy(context, info.prepared_statement, current_rebind);
    if (rebind == RebindQueryInfo::DO_NOT_REBIND && !IsInternalPlanningActive() &&
        TqexHookEnabledForConnection(context) && info.prepared_statement.physical_plan) {
        const auto &root = info.prepared_statement.physical_plan->Root();
        const bool executes_select =
            info.prepared_statement.statement_type == StatementType::SELECT_STATEMENT ||
            (info.prepared_statement.statement_type == StatementType::EXECUTE_STATEMENT &&
             info.prepared_statement.properties.return_type == StatementReturnType::QUERY_RESULT &&
             root.type == PhysicalOperatorType::EXECUTE);
        if (executes_select && !PhysicalPlanContainsStatusFunction(root)) {
            vector<const PhysicalTqexExecution *> owners;
            CollectPreparedNativeOwners(root, owners);
            if (owners.empty() && !PhysicalPlanContainsGpuFragment(root)) {
                RecordPreparedDuckDbFallback();
            }
        }
    }
    return rebind;
}

RebindQueryInfo TqexClientContextState::OnFinalizePrepare(ClientContext &context,
                                                          PreparedStatementData &prepared_statement,
                                                          PreparedStatementMode prepare_mode) {
    bool trigger_broad_cache_barrier = false;
    {
        lock_guard<mutex> guard(state_lock);
        if (internal_planning_depth == 0 && IsPreparedPolicyBarrier(prepared_statement.statement_type)) {
            if (prepared_policy_epoch == std::numeric_limits<uint64_t>::max()) {
                throw OutOfRangeException("TQEX prepared policy epoch exhausted");
            }
            ++prepared_policy_epoch;
            prepared_policy_proof = TqexPreparedPolicyProof();
            const StatementType st = prepared_statement.statement_type;
            trigger_broad_cache_barrier =
                (st == StatementType::ALTER_STATEMENT || st == StatementType::DROP_STATEMENT ||
                 st == StatementType::COPY_STATEMENT || st == StatementType::COPY_DATABASE_STATEMENT ||
                 st == StatementType::VACUUM_STATEMENT || st == StatementType::DETACH_STATEMENT);
        }
    }
    if (trigger_broad_cache_barrier) {
        HandleDmlOrDdlCacheBarrier(context, nullptr, prepared_statement.statement_type);
        ClearTqexResidentCache(this);
    }
    if (IsInternalPlanningActive()) {
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    if (!TqexHookEnabledForConnection(context)) {
        InvalidateOptimizerPlanning();
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    if (!prepared_statement.physical_plan) {
        InvalidateOptimizerPlanning();
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    if (PhysicalPlanContainsStatusFunction(prepared_statement.physical_plan->Root())) {
        if (PhysicalPlanContainsHookStatusCall(prepared_statement.physical_plan->Root())) {
            MarkHookStatusObserved(this);
        }
        InvalidateOptimizerPlanning();
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    const auto execution_mode = GetTqexExecutionMode(context);
    const auto fusion_policy = GetTqexFusionPolicy(context);
    const auto grouped_update_policy = GetTqexGroupedUpdatePolicy(context);
    const auto cuda_graph_policy = GetTqexCudaGraphPolicy(context);
    if (execution_mode == TqexExecutionMode::DUCKDB) {
        InvalidateOptimizerPlanning();
        RecordFusionDecision(fusion_policy, false);
        RecordSupportDecision(execution_mode, "duckdb",
                              TqexSupportDecision(false, TqexSupportCode::MODE_DUCKDB,
                                                  "duckdb mode bypasses TQEX"),
                              0);
        const auto &root = prepared_statement.physical_plan->Root();
        const bool is_prepare_only = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                                     root.type == PhysicalOperatorType::PREPARE;
        const bool executes_query =
            prepared_statement.statement_type == StatementType::SELECT_STATEMENT ||
            (prepared_statement.statement_type == StatementType::EXECUTE_STATEMENT &&
             prepared_statement.properties.return_type == StatementReturnType::QUERY_RESULT);
        if (!is_prepare_only && executes_query) {
            RecordExecutionPath("duckdb_fallback", "duckdb");
        } else {
            RecordExecutionPath("none", "");
        }
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    RecordFinalizedPlan();
    auto &outer_plan = *prepared_statement.physical_plan;
    auto &outer_root = outer_plan.Root();
    bool prepares_select = prepared_statement.statement_type == StatementType::SELECT_STATEMENT;
    PhysicalPlan *select_plan = prepares_select ? &outer_plan : nullptr;
    if (outer_root.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = outer_root.Cast<PhysicalPrepare>();
        prepares_select = prepare.prepared && prepare.prepared->statement_type == StatementType::SELECT_STATEMENT;
        if (prepares_select && prepare.prepared->physical_plan) {
            select_plan = prepare.prepared->physical_plan.get();
        }
    }

    NativePlanCandidate candidate;
    bool reject_duckdb_fallback = false;
    bool candidate_epoch_matched = false;
    if (prepares_select) {
        candidate = TakeNativeCandidate(reject_duckdb_fallback,
                                        candidate_epoch_matched);
    } else {
        InvalidateOptimizerPlanning();
    }
    const bool has_native_candidate_decision =
        candidate_epoch_matched &&
        (static_cast<bool>(candidate.plan) ||
         candidate.decision.code != TqexSupportCode::NOT_EVALUATED);
    const std::string forced_variant = KernelSelector::ActiveForcedVariantEnv();
    if (prepares_select && !forced_variant.empty()) {
        KernelRegistry &registry = EnsureAllKernelVariantsRegisteredOnce();
        PhysicalKernelDescriptor forced_desc;
        const bool forced_known = registry.FindById(forced_variant, forced_desc);
        const bool is_cpu_device = NormalizeTqexDevice(GetTqexDevice(context)) == "cpu";
        string forced_fail_detail;
        if (!forced_known) {
            forced_fail_detail = "UNKNOWN_PHYSICAL_VARIANT: " + forced_variant;
        } else if ((is_cpu_device && !forced_desc.supports_cpu) ||
                   (candidate.plan &&
                    !IsForcedVariantCompatibleWithPlan(*candidate.plan, forced_desc,
                                                       is_cpu_device))) {
            forced_fail_detail = "INELIGIBLE_FORCED_VARIANT: " + forced_variant;
        } else if (!candidate.plan &&
                   candidate.decision.message.find("INELIGIBLE_FORCED_VARIANT") != string::npos) {
            forced_fail_detail = candidate.decision.message;
        }
        if (!forced_fail_detail.empty()) {
            candidate.plan.reset();
            const bool complete_native_required_forced =
                execution_mode == TqexExecutionMode::TQEX_GPU ||
                execution_mode == TqexExecutionMode::TQEX_HYBRID ||
                IsTqexRequired(context) || reject_duckdb_fallback;
            const bool is_prepare_only =
                prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                outer_root.type == PhysicalOperatorType::PREPARE;
            {
                lock_guard<mutex> guard(state_lock);
                state.requested_mode = TqexExecutionModeName(execution_mode);
                state.selected_engine =
                    complete_native_required_forced ? "none" : "duckdb";
                state.support_code = "UNSUPPORTED_OPERATION";
                state.support_message = forced_fail_detail;
                state.support_plan_path = candidate.decision.plan_path;
                state.native_physical_children = 0;
                state.last_native_error = forced_fail_detail;
            }
            if (complete_native_required_forced) {
                RecordExecutionPath("none", "");
                throw NotImplementedException(forced_fail_detail);
            }
            if (is_prepare_only) {
                RecordExecutionPath("none", "");
            } else {
                RecordExecutionPath("duckdb_fallback", "duckdb");
            }
            return RebindQueryInfo::DO_NOT_REBIND;
        }
    }
    if (candidate.plan && execution_mode == TqexExecutionMode::TQEX_GPU &&
        !candidate.plan->supports_gpu) {
        candidate.plan.reset();
        candidate.decision = TqexSupportDecision(
            false, TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE,
            "this native plan currently has only a TQEX CPU/hybrid implementation",
            candidate.decision.plan_path);
    }
    if (candidate.plan && execution_mode == TqexExecutionMode::TQEX_HYBRID &&
        !candidate.plan->supports_hybrid) {
        candidate.plan.reset();
        candidate.decision = TqexSupportDecision(
            false, TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE,
            "this native plan does not have a TQEX hybrid implementation",
            candidate.decision.plan_path);
    }
    if (candidate.plan) {
        candidate.plan->grouped_update_many_policy = grouped_update_policy;
        candidate.plan->cuda_graph_policy = cuda_graph_policy;
        const string dev_str = GetTqexDevice(context);
        const bool no_gpu_needed =
            candidate.plan->kind == NativePlanKind::CONSTANT_ROW ||
            candidate.plan->kind == NativePlanKind::EMPTY_RESULT ||
            candidate.plan->storage_metadata_only ||
            candidate.plan->cpu_small_tzdb_eligible;
        const bool fast_gpu_expected =
            NativeAggregateBackend::IsFastScanReadyNow()
                ? IsFastOnlyGpuRuntimeReady()
                : (NativeAggregateBackend::HasFastGpuDeviceNode() &&
                   KernelSelector::ActiveForcedVariantEnv().empty() &&
                   (!std::getenv("TQEX_LIBTORCH_LIBRARY") ||
                    !std::getenv("TQEX_LIBTORCH_LIBRARY")[0]));
        const bool forbid_lt =
            !no_gpu_needed && NormalizeTqexDevice(dev_str) != "cpu" && fast_gpu_expected;
        auto prepared = PrepareTqexPlan(*candidate.plan, execution_mode, dev_str,
                                        fusion_policy, forbid_lt);
        if (!prepared.supported) {
            candidate.plan.reset();
            candidate.decision = std::move(prepared);
        }
    }
    if (has_native_candidate_decision) {
        RecordFusionDecision(
            fusion_policy,
            candidate.plan &&
                (static_cast<bool>(candidate.plan->fused_expression_program) ||
                 candidate.plan->linear_filter_fusion_selected));
    }
    if (select_plan && candidate.plan && candidate.decision.supported) {
        const auto reusable = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                              outer_root.type == PhysicalOperatorType::PREPARE;
        if (reusable) candidate.plan->prepared_policy_fingerprint = PreparedPolicyFingerprint(context);
        candidate.plan->prepared_owner_generation = NextPreparedOwnerGeneration();
        {
            lock_guard<mutex> guard(state_lock);
            candidate.plan->prepared_policy_epoch = prepared_policy_epoch;
            prepared_policy_proof = TqexPreparedPolicyProof(current_query_epoch,
                candidate.plan->prepared_owner_generation, prepared_policy_epoch);
        }
        auto hook_state = GetOrCreateTqexState(context);
        auto &original_root = select_plan->Root();
        auto &native_root = select_plan->Make<PhysicalTqexExecution>(
            original_root.types, original_root.estimated_cardinality, std::move(candidate.plan), hook_state);
        select_plan->SetRoot(native_root);
        RecordSupportDecision(execution_mode, "tqex", candidate.decision, 0);
        RecordExecutionPath("none", "");
        RecordNativeQueryPlan();
        RecordPhysicalHandoff();
        return RebindQueryInfo::DO_NOT_REBIND;
    }

    if (select_plan && PhysicalPlanContainsGpuFragment(select_plan->Root())) {
        const auto *frag_root =
            dynamic_cast<const PhysicalGpuFragmentSource *>(&select_plan->Root());
        const bool is_whole_query_tcr =
            frag_root && frag_root->GetFragmentPlan() &&
            frag_root->GetFragmentPlan()->tcr_exec_root != nullptr;
        const bool is_prepare_only = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                                     outer_root.type == PhysicalOperatorType::PREPARE;
        if (is_whole_query_tcr) {
            RecordSupportDecision(
                execution_mode, "tqex",
                TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                    "zero-LibTorch GPU fragment execution"),
                0);
            RecordExecutionPath("none", "");
            RecordNativeQueryPlan();
            RecordPhysicalHandoff();
            return RebindQueryInfo::DO_NOT_REBIND;
        }
        const bool complete_native_required_mixed =
            execution_mode == TqexExecutionMode::TQEX_GPU ||
            execution_mode == TqexExecutionMode::TQEX_HYBRID ||
            IsTqexRequired(context) || reject_duckdb_fallback;
        if (!complete_native_required_mixed) {
            RecordSupportDecision(
                execution_mode, "tqex",
                TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                    "GPU fragment leaf pushdown"),
                CountGpuFragmentPhysicalChildren(select_plan->Root()));
            if (is_prepare_only) {
                RecordExecutionPath("none", "");
            } else {
                RecordExecutionPath("fused", "subtree_grouped_fixed_multi_agg");
            }
            return RebindQueryInfo::DO_NOT_REBIND;
        }
    }

    const bool complete_native_required = execution_mode == TqexExecutionMode::TQEX_GPU ||
                                          execution_mode == TqexExecutionMode::TQEX_HYBRID ||
                                          IsTqexRequired(context) ||
                                          reject_duckdb_fallback;
    if (prepares_select && complete_native_required) {
        const auto support_code = candidate.decision.code == TqexSupportCode::NOT_EVALUATED
                                      ? TqexSupportCode::NATIVE_PLAN_UNAVAILABLE
                                      : candidate.decision.code;
        const string detail = candidate.decision.message.empty()
                                  ? "complete childless TQEX plan lowering is not available for this query"
                                  : candidate.decision.message;
        const string message = "NATIVE_PLAN_UNAVAILABLE: " + string(TqexSupportCodeName(support_code)) +
                               ": " + detail;
        RecordSupportDecision(execution_mode, "none",
                              TqexSupportDecision(false, support_code, message,
                                                  candidate.decision.plan_path),
                              0);
        RecordExecutionPath("none", "");
        RecordNativeError(message);
        throw NotImplementedException(message);
    }

    if (select_plan) {
        auto fallback_code = candidate.decision.code == TqexSupportCode::NOT_EVALUATED
                                 ? TqexSupportCode::NATIVE_PLAN_UNAVAILABLE
                                 : candidate.decision.code;
        string fallback_message = candidate.decision.message.empty()
                                      ? "complete childless TQEX plan lowering is not available"
                                      : candidate.decision.message;
        if (!candidate.decision.supported &&
            candidate.decision.code != TqexSupportCode::NOT_EVALUATED) {
            fallback_code = candidate.decision.code;
            if (!candidate.decision.message.empty()) {
                fallback_message = candidate.decision.message;
            }
        }
        RecordSupportDecision(execution_mode, "duckdb",
                              TqexSupportDecision(false, fallback_code, fallback_message,
                                                  candidate.decision.plan_path),
                              0);
        const bool is_prepare_only = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                                     outer_root.type == PhysicalOperatorType::PREPARE;
        if (is_prepare_only) {
            RecordExecutionPath("none", "");
        } else {
            RecordExecutionPath("duckdb_fallback", "duckdb");
        }
    } else if (prepare_mode != PreparedStatementMode::PREPARE_ONLY &&
               prepared_statement.statement_type == StatementType::EXECUTE_STATEMENT &&
               prepared_statement.properties.return_type == StatementReturnType::QUERY_RESULT &&
               outer_root.type == PhysicalOperatorType::EXECUTE) {
        vector<const PhysicalTqexExecution *> owners;
        CollectPreparedNativeOwners(outer_root, owners);
        if (owners.empty() && !PhysicalPlanContainsGpuFragment(outer_root)) {
            RecordPreparedDuckDbFallback();
        }
    }
    return RebindQueryInfo::DO_NOT_REBIND;
}

void TqexClientContextState::RecordNativeQueryExecution(NativePlanKind plan_kind) {
    auto registry = GetOrCreateResidentVarcharDictionaryRegistry();
    auto column_registry = GetOrCreateResidentColumnPageRegistry();
    registry->BeginQuery();
    column_registry->BeginQuery();
    const string default_family = NativePlanKindDefaultOperatorFamily(plan_kind);
    KernelCostFeatures features;
    features.is_cpu_device = true;
    const KernelSelectionResult selection =
        KernelSelector::SelectForLegacyFamily(default_family, features);
    string resolved_variant;
    if (selection.found) {
        resolved_variant = selection.variant_id;
    } else {
        resolved_variant =
            KernelRegistry::Instance().DefaultVariantForLegacyFamily(default_family);
        if (resolved_variant.empty()) {
            resolved_variant = default_family;
        }
    }
    lock_guard<mutex> guard(state_lock);
    state.native_query_executions++;
    state.selected_engine = "tqex";
    state.kernel_tier = "tcr_pipeline";
    state.operator_family = default_family;
    state.physical_variant = std::move(resolved_variant);
    state.last_native_error.clear();
    state.native_scan_time_ns = 0;
    state.native_append_time_ns = 0;
    state.native_compute_time_ns = 0;
    state.stage_scan_cache_hit = false;
    state.stage_scan_cache_bytes = 0;
    state.joined_result_cache_hit = false;
    state.joined_result_cache_bytes = 0;
    state.aggregate_batch_cache_hit = false;
    state.aggregate_batch_cache_bytes = 0;
    state.cuda_graph_hit = false;
}

shared_ptr<TqexClientContextState> GetOrCreateTqexState(ClientContext &context) {
    return context.registered_state->GetOrCreate<TqexClientContextState>(TQEX_STATE_KEY);
}

void RegisterTqexOptimizerHook(const Connection &connection) {
    OptimizerExtension extension;
    extension.pre_optimize_function = CapturePreOptimizedSemanticFilters;
    extension.optimize_function = CaptureOptimizedPlan;
#if defined(TQEX_DUCKDB_HAS_EXTENSION_CALLBACK_MANAGER)
    OptimizerExtension::Register(DBConfig::GetConfig(*connection.context), std::move(extension));
#else
    DBConfig::GetConfig(*connection.context).optimizer_extensions.push_back(std::move(extension));
#endif
}

} // namespace tqex
} // namespace duckdb
