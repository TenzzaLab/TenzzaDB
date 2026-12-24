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
#include "executor/expr_eval_internal.hpp"
#include "executor/ops_agg_ext.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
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

inline void RewriteExprRefsToDense(unique_ptr<Expression> &expr_ptr, const DeviceTable &input,
                                   const std::vector<int32_t> &col_to_dense) {
    if (!expr_ptr) {
        return;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (!input.FindColumnByBinding(cr.binding, col_idx) || col_idx >= col_to_dense.size() ||
            col_to_dense[col_idx] < 0) {
            throw InternalException("OPERATOR_TRY failed to resolve column binding");
        }
        const LogicalType ct = expr_ptr->return_type;
        expr_ptr = make_uniq<BoundReferenceExpression>(ct, static_cast<idx_t>(col_to_dense[col_idx]));
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= col_to_dense.size() || col_to_dense[br.index] < 0) {
            throw InternalException("OPERATOR_TRY failed to resolve positional reference");
        }
        const LogicalType ct = expr_ptr->return_type;
        expr_ptr = make_uniq<BoundReferenceExpression>(ct, static_cast<idx_t>(col_to_dense[br.index]));
        return;
    }
    ExpressionIterator::EnumerateChildren(
        *expr_ptr, [&](unique_ptr<Expression> &child) {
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

    ExpressionExecutor executor(state.exec_ctx.client);
    executor.AddExpression(rewritten_try_op);

    vector<LogicalType> in_types;
    in_types.reserve(dense_types.size());
    for (size_t i = 0u; i < dense_types.size(); ++i) {
        in_types.push_back(dense_types[i]);
    }
    vector<LogicalType> out_types;
    out_types.push_back(rewritten_try_op.return_type);

    ColumnDataCollection out_coll(state.exec_ctx.client, out_types);
    ColumnDataAppendState append_state;
    out_coll.InitializeAppend(append_state);

    DataChunk in_chunk;
    if (!in_types.empty()) {
        in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), in_types);
    }
    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    const uint64_t slab_cap = batch_cap * 64ULL;
    std::vector<HostColumnSlab> slabs(dense_slice.columns.size());
    for (uint64_t slab_off = 0ULL; slab_off < total_rows; slab_off += slab_cap) {
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, total_rows - slab_off);
        if (!in_types.empty()) {
            for (size_t c = 0u; c < dense_slice.columns.size(); ++c) {
                DownloadColumnSlabToHost(dense_slice.columns[c], slab_off, slab_rows,
                                         state.device_id, slabs[c]);
            }
        }
        for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
            if (!in_types.empty()) {
                in_chunk.Reset();
                for (size_t c = 0u; c < dense_slice.columns.size(); ++c) {
                    CopyHostSlabToVector(slabs[c], local_off, batch, in_chunk.data[c]);
                }
            }
            in_chunk.SetCardinality(static_cast<idx_t>(batch));
            out_chunk.Reset();
            executor.Execute(in_chunk, out_chunk);
            out_coll.Append(append_state, out_chunk);
        }
    }

    vector<ColumnBinding> single_binding;
    single_binding.push_back(ColumnBinding(0, 0));
    DeviceTable uploaded = UploadCollectionToTable(out_coll, single_binding, state.device_id);
    return std::move(uploaded.columns[0]);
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

    if (!root_already_failed) {
        try {
            DeviceColumn gpu_res = EvaluateExprOnGpu(state, sub, *rewritten_op.children[0], site);
            if (gpu_res.logical_type != rewritten_op.return_type) {
                gpu_res = CastColumnOnGpu(state, gpu_res, rewritten_op.return_type);
            }
            return gpu_res;
        } catch (const std::exception &ex) {
            if (!IsTryCatchableExecutionError(ex)) {
                throw;
            }
        }
    }

    // Single failing row under TRY(...) is guaranteed SQL NULL (0 host rows).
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

    vector<LogicalType> one_type;
    one_type.push_back(rewritten_op.return_type);
    vector<ColumnBinding> one_binding;
    one_binding.push_back(ColumnBinding(0, 0));

    DeviceTable lt;
    lt.row_count = left_col.row_count;
    lt.device_id = state.device_id;
    lt.bindings = one_binding;
    lt.columns.push_back(std::move(left_col));

    DeviceTable rt;
    rt.row_count = right_col.row_count;
    rt.device_id = state.device_id;
    rt.bindings = one_binding;
    rt.columns.push_back(std::move(right_col));

    std::vector<DeviceTable> parts;
    parts.push_back(std::move(lt));
    parts.push_back(std::move(rt));
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, parts, one_type, one_binding);
    return std::move(merged.columns[0]);
}

} // namespace try_op_detail

// Evaluates DuckDB 1.3.0 BoundOperatorExpression(ExpressionType::OPERATOR_TRY) natively on GPU
// with exact per-row error-to-NULL semantics across all catchable execution errors.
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
    bool tried_fast_path = false;

    // Fast Path 1: TRY(CAST(x AS T)) -> GPU TRY_CAST (100% GPU-native, 0 host rows).
    if (child.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        tried_fast_path = true;
        try {
            unique_ptr<Expression> cast_copy = child.Copy();
            BoundCastExpression &bc = cast_copy->Cast<BoundCastExpression>();
            bc.try_cast = true;
            DeviceColumn res = EvaluateExprOnGpu(state, input, bc, site);
            if (res.logical_type != op.return_type) {
                res = CastColumnOnGpu(state, res, op.return_type);
            }
            return res;
        } catch (const std::exception &ex) {
            if (!try_op_detail::IsTryCatchableExecutionError(ex)) {
                throw;
            }
        }
    }

    // Fast Path 2: TRY(strptime(s, fmt)) -> GPU try_strptime (100% GPU-native, 0 host rows).
    if (!tried_fast_path && child.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = child.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "strptime" && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
            tried_fast_path = true;
            try {
                unique_ptr<Expression> fn_copy = child.Copy();
                BoundFunctionExpression &tfn = fn_copy->Cast<BoundFunctionExpression>();
                tfn.function.name = "try_strptime";
                DeviceColumn res = EvaluateExprOnGpu(state, input, tfn, site);
                if (res.logical_type != op.return_type) {
                    res = CastColumnOnGpu(state, res, op.return_type);
                }
                return res;
            } catch (const std::exception &ex) {
                if (!try_op_detail::IsTryCatchableExecutionError(ex)) {
                    throw;
                }
            }
        }
    }

    // Fast Path 3: Optimistic 100% GPU evaluation of arbitrary child expression.
    // Returns immediately with 0 host rows whenever no row triggers an execution error.
    if (!tried_fast_path) {
        try {
            DeviceColumn res = EvaluateExprOnGpu(state, input, child, site);
            if (res.logical_type != op.return_type) {
                res = CastColumnOnGpu(state, res, op.return_type);
            }
            return res;
        } catch (const std::exception &ex) {
            if (!try_op_detail::IsTryCatchableExecutionError(ex)) {
                throw;
            }
        }
    }

    // General Path: At least one row threw a catchable execution error.
    // Compact to referenced columns (+ surviving filter mask if active) and isolate failing rows.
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

    // Respect input.filter_bitmask so masked-out rows are never evaluated and cannot taint active rows.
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
        const size_t orig_c = ref_cols[i];
        active_dense.bindings.push_back(ColumnBinding(0, static_cast<idx_t>(i)));
        if (compacted_by_mask) {
            active_dense.columns.push_back(
                GatherColumn(input.columns[orig_c], reinterpret_cast<const int32_t *>(ids_ptr),
                             surviving, false, state.device_id));
            state.RecordKernelLaunch(1ULL);
        } else {
            active_dense.columns.push_back(ShareColumn(input.columns[orig_c]));
        }
    }
    owned_ids.Reset();

    // If compacted by filter bitmask, retry full GPU evaluation once on surviving rows only.
    if (compacted_by_mask) {
        try {
            DeviceColumn active_gpu =
                EvaluateExprOnGpu(state, active_dense, *rewritten_op.children[0], site);
            if (active_gpu.logical_type != op.return_type) {
                active_gpu = CastColumnOnGpu(state, active_gpu, op.return_type);
            }
            return expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
                state, active_gpu, input.filter_bitmask, input.row_count);
        } catch (const std::exception &ex) {
            if (!try_op_detail::IsTryCatchableExecutionError(ex)) {
                throw;
            }
        }
    }

    DeviceColumn active_res;
    if (ref_cols.empty() && !rewritten_op.IsVolatile()) {
        // Non-volatile constant TRY(...) with 0 column refs: evaluate 1 row and broadcast on GPU.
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
            /*root_already_failed=*/true, splits_left);
    }

    if (compacted_by_mask) {
        return expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
            state, active_res, input.filter_bitmask, input.row_count);
    }
    return active_res;
}

} // namespace tenzza
} // namespace duckdb
