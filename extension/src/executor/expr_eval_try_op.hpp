// SPDX-License-Identifier: Apache-2.0
// Temporal TRY routing changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU evaluator for DuckDB 1.3.0 SQL TRY(...) (`BoundOperatorExpression::OPERATOR_TRY`).
// Specialize null-propagating conversions, evaluate checked expressions with
// row validity, then isolate residual execution errors on the active input.
// Strict -std=c++11; zero speculative Try* route-probing helpers.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/ops_agg_ext.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"

#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstdint>
#include <exception>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     DeviceBuffer &owned_ids, const uint32_t *&ids_ptr,
                                     uint64_t &surviving_out);
DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &compacted,
                                               const DeviceBuffer &filter_bitmask,
                                               uint64_t total_rows);
} // namespace expr_eval_detail

namespace sql_try_op_detail {

inline bool IsSqlTryCatchableExecutionError(const std::exception &ex) {
    ErrorData err(ex);
    return Exception::IsExecutionError(err.Type());
}

inline bool EvalSqlTryGpuCatchable(ExecRuntimeState &state, const DeviceTable &tbl,
                                   const Expression &expr, const LogicalType &target_type,
                                   ExprLoweringSite site, DeviceColumn &out_col,
                                   bool isolate = false,
                                   const CompiledExprNode *compiled_opt = nullptr) {
    try {
        if (isolate) {
#ifndef __APPLE__
            if (expr_eval_detail::EvalViaExprProgramLowerer(state, tbl, expr, site, out_col, true)) return true;
#endif
            if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
                dyn_dispatch::EvalNullableTemporalOnGpu(state, tbl, expr.Cast<BoundFunctionExpression>(),
                                                        site, out_col)) return true;
        }
        DeviceColumn res = EvaluateExprOnGpu(state, tbl, expr, site, compiled_opt);
        if (res.logical_type != target_type) res = CastColumnOnGpu(state, res, target_type);
        out_col = std::move(res);
        return true;
    } catch (const std::exception &ex) {
        if (!IsSqlTryCatchableExecutionError(ex)) throw;
        return false;
    }
}

// Only strict parents preserve a converted NULL. Rewriting across e.g.
// COALESCE would let it select the next argument after a failed cast.
inline void LowerStrictConversions(Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        auto &cast = expr.Cast<BoundCastExpression>();
        cast.try_cast = true;
        LowerStrictConversions(*cast.child);
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = expr.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "strptime" && fn.children.size() == 2u &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            (fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS)) {
            fn.function.name = "__tenzza_try_op_strptime";
        }
        if (fn.function.null_handling == FunctionNullHandling::DEFAULT_NULL_HANDLING)
            for (auto &child : fn.children) LowerStrictConversions(*child);
    }
}

// A failed cast must stay NULL even when a parent consumes ordinary NULLs.
// Branch on the original input before conversion to keep COALESCE lazy.
inline unique_ptr<Expression> LowerSqlTryNullConsumer(const Expression &expr) {
    const auto type = expr.GetExpressionType();
    const bool coalesce = type == ExpressionType::OPERATOR_COALESCE;
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        (!coalesce && type != ExpressionType::OPERATOR_IS_NULL && type != ExpressionType::OPERATOR_IS_NOT_NULL))
        return nullptr;
    const auto &args = expr.Cast<BoundOperatorExpression>().children;
    if (args.size() < (coalesce ? 2u : 1u) || args[0]->GetExpressionClass() != ExpressionClass::BOUND_CAST) return nullptr;
    auto result = args[0]->Copy();
    Expression *source = result.get();
    while (source->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        auto &cast = source->Cast<BoundCastExpression>();
        if (cast.try_cast || plan::ClassifyExprLeafCapability(cast) != plan::ExprGpuCapability::NATIVE_GPU) return nullptr;
        cast.try_cast = true;
        source = cast.child.get();
    }
    if (source->IsVolatile() || source->return_type.id() != LogicalTypeId::VARCHAR) return nullptr;
    auto is_null = [](unique_ptr<Expression> arg) {
        auto check = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
        check->children.push_back(std::move(arg));
        return check;
    };
    auto original_null = is_null(source->Copy());
    unique_ptr<Expression> on_null;
    if (coalesce) {
        auto tail = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, expr.return_type);
        auto rest = expr.Copy();
        auto &children = rest->Cast<BoundOperatorExpression>().children;
        children.erase(children.begin());
        tail->children.push_back(children.size() == 1u ? std::move(children[0]) : std::move(rest));
        on_null = std::move(tail);
    } else {
        const bool want_null = type == ExpressionType::OPERATOR_IS_NULL;
        on_null = make_uniq<BoundConstantExpression>(Value::BOOLEAN(want_null));
        result = make_uniq<BoundCaseExpression>(is_null(std::move(result)),
            make_uniq<BoundConstantExpression>(Value(LogicalType::BOOLEAN)),
            make_uniq<BoundConstantExpression>(Value::BOOLEAN(!want_null)));
    }
    return make_uniq<BoundCaseExpression>(std::move(original_null), std::move(on_null), std::move(result));
}

inline void RewriteExprRefsToDense(unique_ptr<Expression> &expr_ptr, const DeviceTable &input,
                                   const std::vector<int32_t> &col_to_dense) {
    if (!expr_ptr) return;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t slot = 0u;
        if (!fused_stage_op::ResolveBoundColSlot(input, *expr_ptr, slot) || col_to_dense[slot] < 0)
            throw InternalException("[OWNER:EXECUTOR_EXEC] OPERATOR_TRY failed to resolve column reference");
        expr_ptr = make_uniq<BoundReferenceExpression>(expr_ptr->return_type, static_cast<idx_t>(col_to_dense[slot]));
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        RewriteExprRefsToDense(child, input, col_to_dense);
    });
}

inline DeviceColumn EvalSqlTrySlab(ExecRuntimeState &state, const DeviceTable &tbl, const Expression &op) {
    std::vector<const DeviceColumn *> cols;
    std::vector<LogicalType> types;
    for (const auto &col : tbl.columns) {
        cols.push_back(&col);
        types.push_back(col.logical_type);
    }
    state.stats.host_scalar_rows += tbl.row_count;
    return dyn_dispatch::ExecuteHostExprSlabsOnDuckDb(state, op, cols, types, tbl.row_count);
}

inline DeviceColumn EvalSqlTryRangeBinarySplit(ExecRuntimeState &state,
                                               const DeviceTable &active_dense_tbl,
                                               const BoundOperatorExpression &rewritten_op,
                                               ExprLoweringSite site, uint64_t lo, uint64_t hi,
                                               bool root_already_failed, uint32_t &splits_left) {
    const uint64_t len = hi - lo;
    if (len == 0ULL) {
        return MakeAllNullColumnOnGpu(rewritten_op.return_type, 0ULL, state.device_id);
    }
    DeviceTable sub = (lo == 0ULL && len == active_dense_tbl.row_count)
                          ? ShareTable(active_dense_tbl)
                          : SliceTable(active_dense_tbl, lo, len, state.device_id);
    DeviceColumn gpu_res;
    if (!root_already_failed &&
        EvalSqlTryGpuCatchable(state, sub, *rewritten_op.children[0], rewritten_op.return_type, site,
                               gpu_res)) {
        return gpu_res;
    }
    if (len == 1ULL) {
        return MakeAllNullColumnOnGpu(rewritten_op.return_type, 1ULL, state.device_id);
    }
    // Operators without a per-row error channel must not launch a kernel per
    // invalid value on dense failures. Count any remaining slab work explicitly.
    if (!splits_left) return EvalSqlTrySlab(state, sub, rewritten_op);
    --splits_left;
    const uint64_t mid = lo + len / 2ULL;
    vector<LogicalType> one_type(1, rewritten_op.return_type);
    vector<ColumnBinding> one_binding(1, ColumnBinding(0, 0));
    std::vector<DeviceTable> parts(2);
    for (size_t i = 0; i < parts.size(); ++i) {
        auto &part = parts[i];
        part.device_id = state.device_id;
        part.bindings = one_binding;
        part.columns.push_back(EvalSqlTryRangeBinarySplit(state, active_dense_tbl, rewritten_op, site,
                                                          i ? mid : lo, i ? hi : mid, false, splits_left));
        part.row_count = part.columns[0].row_count;
    }
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, parts, one_type, one_binding);
    return std::move(merged.columns[0]);
}

} // namespace sql_try_op_detail

inline DeviceColumn EvalSqlTryOperatorOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const BoundOperatorExpression &op,
    ExprLoweringSite site = ExprLoweringSite::PROJECTION,
    const CompiledExprNode *compiled_opt = nullptr) {
    if (op.children.size() != 1u || !op.children[0]) {
        throw InternalException("[OWNER:PLANNER_LOWER] OPERATOR_TRY requires exactly 1 child expression");
    }
    if (input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(op.return_type, 0ULL, state.device_id);
    }

    const Expression &child = *op.children[0];
    const CompiledExprNode *child_compiled =
        (compiled_opt != nullptr && !compiled_opt->children.empty() && compiled_opt->children[0] &&
         compiled_opt->children[0]->source_expr == &child)
            ? compiled_opt->children[0].get()
            : nullptr;
    plan::ExprCapabilityOptions opts;
    opts.reject_volatile = false;
    const bool masked_host = plan::ClassifyExprGpuCapability(child, nullptr, opts) == plan::ExprGpuCapability::UNSUPPORTED &&
        plan::ClassifyExprGpuCapability(op, nullptr, opts) == plan::ExprGpuCapability::ALLOWED_MASKED_HOST;
    dyn_dispatch::ScopedAllowMaskedTryHostGuard scope(state, masked_host);
    const bool masked_cast = masked_host && child.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
        plan::ClassifyExprLeafCapability(child, nullptr, opts) == plan::ExprGpuCapability::UNSUPPORTED;
    DeviceColumn fast_res;
    if (!masked_cast) {
        if (child.GetExpressionClass() == ExpressionClass::BOUND_CAST ||
            (child.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
             CanonicalFuncName(child.Cast<BoundFunctionExpression>()) == "strptime")) {
            auto copy = child.Copy();
            sql_try_op_detail::LowerStrictConversions(*copy);
            if (sql_try_op_detail::EvalSqlTryGpuCatchable(state, input, *copy, op.return_type, site, fast_res)) return fast_res;
        } else if (sql_try_op_detail::EvalSqlTryGpuCatchable(state, input, child, op.return_type, site, fast_res, false, child_compiled)) {
            return fast_res;
        }
    }

    // Compact to referenced columns and surviving rows before any retry or host bridge.
    std::vector<uint8_t> col_needed(input.columns.size(), 0u);
    bool all_resolved = true;
    expr_eval_detail::CollectReferencedInputCols(op, input, col_needed, all_resolved);
    if (!all_resolved) {
        throw InternalException("[OWNER:EXECUTOR_EXEC] OPERATOR_TRY references unresolved input column");
    }
    std::vector<size_t> ref_cols;
    std::vector<int32_t> col_to_dense(input.columns.size(), -1);
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        if (col_needed[c] != 0u) {
            col_to_dense[c] = static_cast<int32_t>(ref_cols.size());
            ref_cols.push_back(c);
        }
    }
    unique_ptr<Expression> rewritten_ptr = op.Copy();
    sql_try_op_detail::RewriteExprRefsToDense(rewritten_ptr, input, col_to_dense);
    const BoundOperatorExpression &rewritten_op = rewritten_ptr->Cast<BoundOperatorExpression>();

    DeviceBuffer owned_ids;
    const uint32_t *ids_ptr = nullptr;
    uint64_t surviving = input.row_count;
    const bool compacted_by_mask =
        expr_eval_detail::ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr,
                                                          surviving) &&
        surviving < input.row_count;
    if (compacted_by_mask && surviving == 0ULL) {
        return MakeAllNullColumnOnGpu(op.return_type, input.row_count, state.device_id);
    }

    DeviceTable active_dense;
    active_dense.row_count = compacted_by_mask ? surviving : input.row_count;
    active_dense.device_id = state.device_id;
    active_dense.columns.reserve(ref_cols.size());
    active_dense.bindings.reserve(ref_cols.size());
    for (size_t i = 0u; i < ref_cols.size(); ++i) {
        active_dense.bindings.push_back(ColumnBinding(0, static_cast<idx_t>(i)));
        if (compacted_by_mask) {
            active_dense.columns.push_back(
                GatherColumn(input.columns[ref_cols[i]], reinterpret_cast<const int32_t *>(ids_ptr),
                             surviving, false, state.device_id));
            state.RecordKernelLaunch(1ULL);
        } else {
            active_dense.columns.push_back(ShareColumn(input.columns[ref_cols[i]]));
        }
    }
    owned_ids.Reset();

    DeviceColumn active_res;
    if (masked_cast) {
        active_res = sql_try_op_detail::EvalSqlTrySlab(state, active_dense, rewritten_op);
    } else if (ref_cols.empty() && !rewritten_op.IsVolatile()) {
        active_res = MakeAllNullColumnOnGpu(op.return_type, active_dense.row_count, state.device_id);
    } else {
        auto retry = sql_try_op_detail::LowerSqlTryNullConsumer(*rewritten_op.children[0]);
        if (!retry) {
            retry = rewritten_op.children[0]->Copy();
            if (!masked_host) sql_try_op_detail::LowerStrictConversions(*retry);
        }
        if (!sql_try_op_detail::EvalSqlTryGpuCatchable(state, active_dense, *retry, op.return_type, site, active_res, true)) {
            uint32_t splits_left = 32u;
            active_res = sql_try_op_detail::EvalSqlTryRangeBinarySplit(
                state, active_dense, rewritten_op, site, 0ULL, active_dense.row_count, true, splits_left);
        }
    }
    return compacted_by_mask
               ? expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
                     state, active_res, input.filter_bitmask, input.row_count)
               : std::move(active_res);
}

} // namespace tenzza
} // namespace duckdb
