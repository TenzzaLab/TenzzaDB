// SPDX-License-Identifier: Apache-2.0
// Native GPU evaluator for DuckDB 1.3.0 BoundOperatorExpression(OPERATOR_TRY).
// Fast paths:
//   1. TRY(CAST(x AS T))        -> GPU TRY_CAST (0 host rows)
//   2. TRY(strptime(s, fmt))    -> GPU try_strptime (0 host rows)
//   3. General TRY(child_expr)  -> optimistic 100% GPU evaluation (0 host rows when no row fails),
//      with filter-compacted GPU binary-split isolation + DuckDB OPERATOR_TRY on failing leaf slices.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/ops_agg_ext.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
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

namespace try_op_detail {

inline bool IsTryCatchableExecutionError(const std::exception &ex) {
    ErrorData err(ex);
    return Exception::IsExecutionError(err.Type());
}

inline bool TryEvalGpuCatchable(ExecRuntimeState &state, const DeviceTable &tbl,
                                const Expression &expr, const LogicalType &target_type,
                                ExprLoweringSite site, DeviceColumn &out_col) {
    try {
        DeviceColumn res = EvaluateExprOnGpu(state, tbl, expr, site);
        if (res.logical_type != target_type) res = CastColumnOnGpu(state, res, target_type);
        out_col = std::move(res);
        return true;
    } catch (const std::exception &ex) {
        if (!IsTryCatchableExecutionError(ex)) throw;
        return false;
    }
}

inline void RewriteExprRefsToDense(unique_ptr<Expression> &expr_ptr, const DeviceTable &input,
                                   const std::vector<int32_t> &col_to_dense) {
    if (!expr_ptr) return;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (!input.FindColumnByBinding(cr.binding, col_idx) || col_idx >= col_to_dense.size() ||
            col_to_dense[col_idx] < 0) {
            throw InternalException("OPERATOR_TRY failed to resolve column binding");
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(expr_ptr->return_type,
                                                       static_cast<idx_t>(col_to_dense[col_idx]));
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= col_to_dense.size() || col_to_dense[br.index] < 0) {
            throw InternalException("OPERATOR_TRY failed to resolve positional reference");
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(expr_ptr->return_type,
                                                       static_cast<idx_t>(col_to_dense[br.index]));
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        RewriteExprRefsToDense(child, input, col_to_dense);
    });
}

inline DeviceColumn EvalTryDenseSliceViaDuckDb(ExecRuntimeState &state,
                                               const DeviceTable &dense_slice,
                                               const Expression &rewritten_try_op,
                                               const std::vector<LogicalType> &dense_types,
                                               uint64_t row_count_override = 0ULL) {
    const uint64_t total_rows =
        (row_count_override > 0ULL) ? row_count_override : dense_slice.row_count;
    if (total_rows == 0ULL) {
        return MakeAllNullColumnOnGpu(rewritten_try_op.return_type, 0ULL, state.device_id);
    }
    state.stats.host_scalar_rows += total_rows;
    std::vector<const DeviceColumn *> col_ptrs;
    col_ptrs.reserve(dense_slice.columns.size());
    for (size_t c = 0u; c < dense_slice.columns.size(); ++c) {
        col_ptrs.push_back(&dense_slice.columns[c]);
    }
    return dyn_dispatch::ExecuteHostExprSlabsOnDuckDb(state, rewritten_try_op, col_ptrs,
                                                      dense_types, total_rows, false);
}

inline DeviceColumn EvalTryRangeBinarySplit(ExecRuntimeState &state,
                                            const DeviceTable &active_dense_tbl,
                                            const BoundOperatorExpression &rewritten_op,
                                            const std::vector<LogicalType> &dense_types,
                                            ExprLoweringSite site, uint64_t lo, uint64_t hi,
                                            bool root_already_failed, uint32_t &splits_left) {
    static const uint64_t kLeafHostThreshold = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    const uint64_t len = hi - lo;
    if (len == 0ULL) {
        return MakeAllNullColumnOnGpu(rewritten_op.return_type, 0ULL, state.device_id);
    }
    DeviceTable sub = (lo == 0ULL && len == active_dense_tbl.row_count)
                          ? ShareTable(active_dense_tbl)
                          : SliceTable(active_dense_tbl, lo, len, state.device_id);
    DeviceColumn gpu_res;
    if (!root_already_failed &&
        TryEvalGpuCatchable(state, sub, *rewritten_op.children[0], rewritten_op.return_type, site,
                            gpu_res)) {
        return gpu_res;
    }
    if (len == 1ULL) {
        return MakeAllNullColumnOnGpu(rewritten_op.return_type, 1ULL, state.device_id);
    }
    if (len <= kLeafHostThreshold || splits_left == 0u) {
        return EvalTryDenseSliceViaDuckDb(state, sub, rewritten_op, dense_types);
    }

    --splits_left;
    const uint64_t mid = lo + len / 2ULL;
    DeviceColumn left_col = EvalTryRangeBinarySplit(state, active_dense_tbl, rewritten_op,
                                                    dense_types, site, lo, mid, false, splits_left);
    DeviceColumn right_col = EvalTryRangeBinarySplit(state, active_dense_tbl, rewritten_op,
                                                     dense_types, site, mid, hi, false, splits_left);
    vector<LogicalType> one_type(1, rewritten_op.return_type);
    vector<ColumnBinding> one_binding(1, ColumnBinding(0, 0));
    auto wrap_single = [&](DeviceColumn &&col) -> DeviceTable {
        DeviceTable t;
        t.row_count = col.row_count;
        t.device_id = state.device_id;
        t.bindings = one_binding;
        t.columns.push_back(std::move(col));
        return t;
    };
    std::vector<DeviceTable> parts;
    parts.push_back(wrap_single(std::move(left_col)));
    parts.push_back(wrap_single(std::move(right_col)));
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, parts, one_type, one_binding);
    return std::move(merged.columns[0]);
}

} // namespace try_op_detail

inline DeviceColumn TryEvalBoundOperatorTryOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const BoundOperatorExpression &op,
    ExprLoweringSite site = ExprLoweringSite::PROJECTION) {
    if (op.children.size() != 1u || !op.children[0]) {
        throw InternalException("OPERATOR_TRY requires exactly 1 child expression");
    }
    if (input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(op.return_type, 0ULL, state.device_id);
    }

    const Expression &child = *op.children[0];
    DeviceColumn fast_res;
    const bool masked_cast = child.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
        plan::ClassifyExprLeafCapability(op) == plan::ExprGpuCapability::ALLOWED_MASKED_HOST &&
        dyn_dispatch::IsInsideAllowedMaskedTryHostScope(state);
    bool tried_fast = masked_cast;

    // Fast Path 1: TRY(CAST(x AS T)) -> GPU TRY_CAST
    if (!masked_cast && child.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        tried_fast = true;
        unique_ptr<Expression> cast_copy = child.Copy();
        cast_copy->Cast<BoundCastExpression>().try_cast = true;
        if (try_op_detail::TryEvalGpuCatchable(state, input, *cast_copy, op.return_type, site,
                                               fast_res)) {
            return fast_res;
        }
    }
    // Fast Path 2: TRY(strptime(s, fmt)) -> GPU strptime with try_mode=2 (preserves 'infinity'/'epoch')
    if (!tried_fast && child.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = child.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "strptime" && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            (fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS)) {
            tried_fast = true;
            unique_ptr<Expression> fn_copy = child.Copy();
            fn_copy->Cast<BoundFunctionExpression>().function.name = "__tenzza_try_op_strptime";
            if (try_op_detail::TryEvalGpuCatchable(state, input, *fn_copy, op.return_type, site,
                                                   fast_res)) {
                return fast_res;
            }
        }
    }
    // Fast Path 3: Optimistic 100% GPU evaluation of arbitrary child expression
    if (!tried_fast &&
        try_op_detail::TryEvalGpuCatchable(state, input, child, op.return_type, site, fast_res)) {
        return fast_res;
    }

    // General Path: Compact to referenced columns (+ filter mask) and binary-split failing rows.
    std::vector<uint8_t> col_needed(input.columns.size(), 0u);
    bool all_resolved = true;
    expr_eval_detail::CollectReferencedInputCols(op, input, col_needed, all_resolved);
    if (!all_resolved) {
        throw InternalException("OPERATOR_TRY references unresolved input column");
    }
    std::vector<size_t> ref_cols;
    std::vector<int32_t> col_to_dense(input.columns.size(), -1);
    std::vector<LogicalType> dense_types;
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        if (col_needed[c] != 0u) {
            col_to_dense[c] = static_cast<int32_t>(ref_cols.size());
            ref_cols.push_back(c);
            dense_types.push_back(input.columns[c].logical_type);
        }
    }
    unique_ptr<Expression> rewritten_ptr = op.Copy();
    try_op_detail::RewriteExprRefsToDense(rewritten_ptr, input, col_to_dense);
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

    if (!masked_cast && compacted_by_mask &&
        try_op_detail::TryEvalGpuCatchable(state, active_dense, *rewritten_op.children[0],
                                           op.return_type, site, fast_res)) {
        return expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
            state, fast_res, input.filter_bitmask, input.row_count);
    }

    DeviceColumn active_res;
    if (masked_cast) {
        active_res = try_op_detail::EvalTryDenseSliceViaDuckDb(state, active_dense, rewritten_op, dense_types);
    } else if (ref_cols.empty() && !rewritten_op.IsVolatile()) {
        DeviceColumn one_row = try_op_detail::EvalTryDenseSliceViaDuckDb(
            state, active_dense, rewritten_op, dense_types, 1ULL);
        if (active_dense.row_count == 1ULL) {
            active_res = std::move(one_row);
        } else {
            DeviceColumn zeros = MakeConstantColumnOnGpu(
                Value::INTEGER(0), LogicalType::INTEGER, active_dense.row_count, state.device_id);
            active_res = GatherColumn(one_row, zeros.data.As<int32_t>(), active_dense.row_count,
                                      false, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
    } else {
        uint32_t splits_left = 32u;
        active_res = try_op_detail::EvalTryRangeBinarySplit(
            state, active_dense, rewritten_op, dense_types, site, 0ULL, active_dense.row_count,
            true, splits_left);
    }
    return compacted_by_mask
               ? expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
                     state, active_res, input.filter_bitmask, input.row_count)
               : std::move(active_res);
}

} // namespace tenzza
} // namespace duckdb
