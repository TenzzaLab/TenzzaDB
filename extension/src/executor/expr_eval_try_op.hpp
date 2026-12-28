// SPDX-License-Identifier: Apache-2.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Temporal TRY routing changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU evaluator for DuckDB 1.3.0 SQL TRY(...) (`BoundOperatorExpression::OPERATOR_TRY`).
// Specialize null-propagating conversions, evaluate checked expressions with
// row validity, then isolate residual execution errors on the active input.
// Strict -std=c++11; zero speculative Try* route-probing helpers.
#pragma once

#include "../../../engine/common/try_evaluation.hpp"
#include "plan/expr_cast_policy.hpp"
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
                                               bool root_already_failed, bool allow_host, uint32_t &splits_left) {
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
    // A subdivision budget cannot authorize host execution. Native
    // residuals stay on device down to the individual failing row.
    if (allow_host && !splits_left) return EvalSqlTrySlab(state, sub, rewritten_op);
    if (splits_left) --splits_left;
    const uint64_t mid = lo + len / 2ULL;
    vector<LogicalType> one_type(1, rewritten_op.return_type);
    vector<ColumnBinding> one_binding(1, ColumnBinding(0, 0));
    std::vector<DeviceTable> parts(2);
    for (size_t i = 0; i < parts.size(); ++i) {
        auto &part = parts[i];
        part.device_id = state.device_id;
        part.bindings = one_binding;
        part.columns.push_back(EvalSqlTryRangeBinarySplit(state, active_dense_tbl, rewritten_op, site,
                                                          i ? mid : lo, i ? hi : mid, false, allow_host, splits_left));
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

    if (compiled_opt && compiled_opt->interval_parse != IntervalParseOp::None) {
        const auto mode = compiled_opt->interval_parse;
        auto source = EvaluateExprOnGpu(state, input, *compiled_opt->nullable_retry, site,
                                        compiled_opt->children[0].get());
        DeviceColumn parsed;
        if (!dyn_dispatch::EvalCastOrTryCastVarcharOnGpu(state, input, source, op.return_type,
                                                         true, parsed, mode))
            throw NotImplementedException("[OWNER:EXECUTOR_EXEC] Native interval parser unavailable");
        if (mode == IntervalParseOp::IsNotNull)
            return expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_NOT, parsed, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        return parsed;
    }
    const bool nullable_input = compiled_opt && compiled_opt->nullable_input;
    const Expression &child = nullable_input ? *compiled_opt->nullable_retry : *op.children[0];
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
    const Expression *retry = !nullable_input && !masked_host && compiled_opt ? compiled_opt->nullable_retry.get() : nullptr;
    if (retry && compiled_opt->nullable_cast_spec) {
        DeviceColumn source = EvaluateExprOnGpu(state, input, *retry, site);
        const auto target = ResolveColumnType(op.return_type).dtype;
        fused_stage_op::ExprProgBuilder cast(1u, target, ::tenzza::try_evaluation::kExprNullOnError);
        cast.Col(0u, 0u, static_cast<uint8_t>(source.dtype));
        cast.Emit(TENZZA_EOP_CAST, 1u, 0u, 0u, 0u, static_cast<uint8_t>(target),
                  TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW | expr_cast::kLogicalCast,
                  0u, 0LL, compiled_opt->nullable_cast_spec);
        return RunCompiledProgramOnGpu(state, cast.prog, {&source}, op.return_type);
    }
    DeviceColumn fast_res;
    if (!masked_cast) {
        if (retry && compiled_opt->nullable_first) {
            if (sql_try_op_detail::EvalSqlTryGpuCatchable(state, input, *retry, op.return_type, site, fast_res)) return fast_res;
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
    if (nullable_input) rewritten_ptr->Cast<BoundOperatorExpression>().children[0] = child.Copy();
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
        // Preserve the planner-owned expression and remap only the copy
        // used by this retry's compacted input.
        unique_ptr<Expression> dense_retry;
        if (retry) {
            dense_retry = retry->Copy();
            sql_try_op_detail::RewriteExprRefsToDense(dense_retry, input, col_to_dense);
        }
        const auto &operand = retry ? *dense_retry : *rewritten_op.children[0];
        if (!sql_try_op_detail::EvalSqlTryGpuCatchable(state, active_dense, operand, op.return_type, site, active_res, true)) {
            uint32_t splits_left = 32u;
            active_res = sql_try_op_detail::EvalSqlTryRangeBinarySplit(
                state, active_dense, rewritten_op, site, 0ULL, active_dense.row_count, true, masked_host, splits_left);
        }
    }
    return compacted_by_mask
               ? expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
                     state, active_res, input.filter_bitmask, input.row_count)
               : std::move(active_res);
}

} // namespace tenzza
} // namespace duckdb
