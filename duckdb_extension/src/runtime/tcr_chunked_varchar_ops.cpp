// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Zero-LibTorch GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions.
// Strict -std=c++11.

#include "runtime/tcr_chunked_varchar_ops.hpp"

#include "runtime/tcr_fragment_ops_agg_ext.hpp"
#include "runtime/tcr_primitives_api.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

const uint64_t kDefaultChunkRows = 4194304ULL;   // 4M rows (~250-380 MiB flat VARCHAR per chunk)
const uint64_t kMinChunkRows = 65536ULL;         // Minimum adaptive chunk size
const uint64_t kProactiveChunkThreshold = 4194304ULL;
const uint64_t kRollingMergeVarcharBytes = 512ULL << 20;

bool IsShrinkingSingleVarcharFn(const std::string &lname) {
    return lname == "substring" || lname == "substr" || lname == "left" || lname == "right" ||
           lname == "split_part" || lname == "regexp_extract";
}

bool ExprRefsAnyVarcharCol(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        return expr.return_type.id() == LogicalTypeId::VARCHAR;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsAnyVarcharCol(child)) {
            found = true;
        }
    });
    return found;
}

bool ExprRefsAnyVarcharStoreRef(const TcrDeviceTable &input, const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size()) {
            const TcrDeviceColumn &c = input.columns[col_idx];
            return c.dtype == TQEX_TCR_VARCHAR && c.IsStoreRef();
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size()) {
            const TcrDeviceColumn &c = input.columns[br.index];
            return c.dtype == TQEX_TCR_VARCHAR && c.IsStoreRef();
        }
        return false;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsAnyVarcharStoreRef(input, child)) {
            found = true;
        }
    });
    return found;
}

// Returns true iff `expr` outputs an unshrunk full-width VARCHAR derived from a base VARCHAR
// column, while setting `any_xform` if any computed VARCHAR transform exists and
// `needs_proactive_chunk` if any non-shrinking transform operates directly on an unshrunk VARCHAR.
bool AnalyzeVarcharTransformShape(const Expression &expr, bool &any_xform,
                                  bool &needs_proactive_chunk) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        return expr.return_type.id() == LogicalTypeId::VARCHAR;
    }
    bool any_child_unshrunk = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (AnalyzeVarcharTransformShape(child, any_xform, needs_proactive_chunk)) {
            any_child_unshrunk = true;
        }
    });

    const bool is_computed_varchar =
        expr.return_type.id() == LogicalTypeId::VARCHAR &&
        (cls == ExpressionClass::BOUND_FUNCTION || cls == ExpressionClass::BOUND_CAST ||
         cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_OPERATOR) &&
        ExprRefsAnyVarcharCol(expr);

    if (!is_computed_varchar) {
        return false;
    }

    any_xform = true;
    bool is_shrinking = false;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        is_shrinking = IsShrinkingSingleVarcharFn(StringUtil::Lower(fn.function.name));
    }
    if (is_shrinking) {
        return false; // Output is now bounded/shrunk (fallback catch still guards extreme rows).
    }
    if (any_child_unshrunk) {
        needs_proactive_chunk = true;
        return true;
    }
    return false;
}

void CollectUsedColsInExpr(const TcrDeviceTable &input, const Expression &expr,
                           std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < used.size()) {
            used[col_idx] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < used.size()) {
            used[br.index] = 1u;
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectUsedColsInExpr(input, child, used);
    });
}

TcrDeviceTable MakeEmptyTableFromSchemaLocal(const vector<LogicalType> &types,
                                             const vector<ColumnBinding> &bindings,
                                             int32_t device_id) {
    TcrDeviceTable out;
    out.row_count = 0ULL;
    out.device_id = device_id;
    out.bindings = bindings;
    out.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TQEX_TCR_I64;
        }
        out.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return out;
}

// Slices `[chunk_offset, chunk_offset + chunk_rows_inout)` from `src` (or from `d_active_ids` if
// non-null), gathering ONLY columns marked in `used_cols` and auto-halving `chunk_rows_inout` on
// any 32-bit flat VARCHAR offset overflow.
TcrDeviceTable SliceChunkTableOnGpu(const TcrDeviceTable &src,
                                    const std::vector<uint8_t> &used_cols,
                                    const int32_t *d_active_ids_or_null, uint64_t chunk_offset,
                                    uint64_t &chunk_rows_inout, int32_t device_id) {
    while (true) {
        const uint64_t cur_n = chunk_rows_inout;
        TcrDeviceBuffer d_arange;
        const int32_t *d_ids =
            d_active_ids_or_null ? (d_active_ids_or_null + chunk_offset) : nullptr;
        if (d_ids == nullptr) {
            d_arange = MakeArangeI32OnGpu(static_cast<int64_t>(chunk_offset), cur_n, device_id);
            d_ids = d_arange.As<int32_t>();
        }
        try {
            TcrDeviceTable chunk;
            chunk.row_count = cur_n;
            chunk.device_id = device_id;
            chunk.bindings = src.bindings;
            chunk.columns.reserve(src.columns.size());
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                if (c < used_cols.size() && used_cols[c] != 0u) {
                    chunk.columns.push_back(
                        GatherTcrColumn(src.columns[c], d_ids, cur_n, false, device_id));
                } else {
                    chunk.columns.push_back(AllocateDeviceColumn(
                        src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, false,
                        device_id));
                }
            }
            return chunk;
        } catch (const TcrFlatVarcharOverflowException &) {
            if (chunk_rows_inout <= kMinChunkRows) {
                throw;
            }
            chunk_rows_inout = std::max<uint64_t>(kMinChunkRows, chunk_rows_inout / 2ULL);
        }
    }
}

uint64_t TableVarcharBytes(const TcrDeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].dtype == TQEX_TCR_VARCHAR && tbl.columns[c].IsFlat()) {
            total += tbl.columns[c].byte_count;
        }
    }
    return total;
}

bool EvalChunkedFixedExprCore(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const Expression &expr, ExprLoweringSite site,
                              TcrDeviceColumn &out_col) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    TqexTcrDType out_dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(expr.return_type, out_dt)) {
        return false;
    }

    std::vector<uint8_t> used_cols(input.columns.size(), 0u);
    CollectUsedColsInExpr(input, expr, used_cols);
    bool any_used = false;
    for (size_t c = 0u; c < used_cols.size(); ++c) {
        if (used_cols[c] != 0u) {
            any_used = true;
            break;
        }
    }
    if (!any_used) {
        return false;
    }

    std::vector<TcrDeviceTable> chunk_outputs;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, input.row_count);
    while (pos < input.row_count) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, input.row_count - pos);
        while (true) {
            TcrDeviceTable chunk_in =
                SliceChunkTableOnGpu(input, used_cols, nullptr, pos, want, state.device_id);
            try {
                TcrDeviceColumn chunk_col = EvaluateExprOnGpu(state, chunk_in, expr, site);
                TcrDeviceTable one_col;
                one_col.row_count = chunk_col.row_count;
                one_col.device_id = state.device_id;
                one_col.bindings.push_back(ColumnBinding(0, 0));
                one_col.columns.push_back(std::move(chunk_col));
                chunk_outputs.push_back(std::move(one_col));
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const TcrFlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }
    }

    vector<LogicalType> out_types;
    out_types.push_back(expr.return_type);
    vector<ColumnBinding> out_bindings;
    out_bindings.push_back(ColumnBinding(0, 0));
    TcrDeviceTable merged = ConcatTcrTablesOnGpu(state, chunk_outputs, out_types, out_bindings);
    if (merged.columns.size() != 1u) {
        return false;
    }
    out_col = std::move(merged.columns[0]);
    return true;
}

enum ChunkAggDecompKind {
    CHUNK_AGG_COUNT_LIKE = 0,
    CHUNK_AGG_SUM = 1,
    CHUNK_AGG_MIN = 2,
    CHUNK_AGG_MAX = 3,
    CHUNK_AGG_AVG = 4,
};

struct ChunkAggSpecInfo {
    ChunkAggDecompKind kind;
    LogicalType final_type;
    size_t partial_col_a;
    size_t partial_col_b; // Only used for CHUNK_AGG_AVG (count column)
    ChunkAggSpecInfo()
        : kind(CHUNK_AGG_COUNT_LIKE),
          final_type(LogicalType::BIGINT),
          partial_col_a(0u),
          partial_col_b(0u) {}
};

bool AnalyzeDecomposableAggs(const TcrExecNode &agg_node,
                             std::vector<ChunkAggSpecInfo> &infos_out) {
    infos_out.clear();
    if (agg_node.has_grouping_sets || agg_node.has_extended_aggs) {
        return false;
    }
    infos_out.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(agg.function.name);
        ChunkAggSpecInfo info;
        info.final_type = agg.return_type;
        if (lname == "count_star" || lname == "count") {
            info.kind = CHUNK_AGG_COUNT_LIKE;
        } else if (lname == "sum" || lname == "sum_no_overflow" || lname == "fsum") {
            info.kind = CHUNK_AGG_SUM;
        } else if (lname == "min" || lname == "first" || lname == "any_value" ||
                   lname == "arbitrary") {
            info.kind = CHUNK_AGG_MIN;
        } else if (lname == "max") {
            info.kind = CHUNK_AGG_MAX;
        } else if (lname == "avg") {
            if (agg.children.size() != 1u || !agg.children[0]) {
                return false;
            }
            info.kind = CHUNK_AGG_AVG;
        } else {
            return false;
        }
        infos_out.push_back(info);
    }
    return true;
}

TcrDeviceColumn ComputeSafeAvgDivisionOnGpu(TcrExecRuntimeState &state,
                                            const TcrDeviceColumn &sum_f64,
                                            const TcrDeviceColumn &cnt_i64_or_i128) {
    TcrDeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64_or_i128, LogicalType::DOUBLE);
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 7u;
    prog.output_reg = 6u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 7u;

    auto set_ins = [&](uint32_t idx, uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
                       uint8_t rtype) {
        TqexExprInstr &ins = prog.instructions[idx];
        std::memset(&ins, 0, sizeof(ins));
        ins.opcode = op;
        ins.dst_reg = dst;
        ins.src0_reg = s0;
        ins.src1_reg = s1;
        ins.src2_reg = s2;
        ins.result_type = rtype;
    };

    // r0 = sum_f64 (col 0), r1 = cnt_f64 (col 1)
    set_ins(0u, TQEX_EOP_COLUMN, 0u, 0u, 0u, 0u, TQEX_TCR_F64);
    set_ins(1u, TQEX_EOP_COLUMN, 1u, 1u, 0u, 0u, TQEX_TCR_F64);
    // r2 = 0.0, r3 = 1.0 (bit-cast f64 into imm_i64)
    const double d_zero = 0.0;
    const double d_one = 1.0;
    set_ins(2u, TQEX_EOP_CONSTANT, 2u, 0u, 0u, 0u, TQEX_TCR_F64);
    std::memcpy(&prog.instructions[2].imm_i64, &d_zero, sizeof(d_zero));
    set_ins(3u, TQEX_EOP_CONSTANT, 3u, 0u, 0u, 0u, TQEX_TCR_F64);
    std::memcpy(&prog.instructions[3].imm_i64, &d_one, sizeof(d_one));
    // r4 = (r1 > 0.0)
    set_ins(4u, TQEX_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TQEX_TCR_BOOL);
    // r5 = CASE WHEN r4 THEN r1 ELSE 1.0 END
    set_ins(5u, TQEX_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TQEX_TCR_F64);
    // r6 = r0 / r5 (NULL when r0 is NULL, exact sum/cnt when cnt > 0)
    set_ins(6u, TQEX_EOP_DIVIDE, 6u, 0u, 5u, 0u, TQEX_TCR_F64);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

void ExtractActiveIdsOnce(TcrExecRuntimeState &state, const TcrDeviceTable &base_table,
                          TcrDeviceBuffer &owned_ids_out, const int32_t *&ids_ptr_out,
                          uint64_t &active_rows_out) {
    ids_ptr_out = nullptr;
    if (!base_table.has_filter_bitmask) {
        active_rows_out = base_table.row_count;
        return;
    }
    if (base_table.has_filter_surviving_count && base_table.filter_surviving_count == 0ULL) {
        active_rows_out = 0ULL;
        return;
    }
    const bool reuse_cached =
        base_table.device_id == state.device_id && base_table.has_filter_surviving_count &&
        !base_table.filter_surviving_row_ids.Empty() &&
        base_table.filter_surviving_count <= base_table.row_count &&
        base_table.filter_surviving_count * sizeof(uint32_t) <=
            base_table.filter_surviving_row_ids.SizeBytes();
    if (reuse_cached) {
        ids_ptr_out = base_table.filter_surviving_row_ids.As<int32_t>();
        active_rows_out = base_table.filter_surviving_count;
        return;
    }
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    const uint64_t cap =
        (base_table.has_filter_surviving_count &&
         base_table.filter_surviving_count <= base_table.row_count)
            ? std::max<uint64_t>(1ULL, base_table.filter_surviving_count)
            : std::max<uint64_t>(1ULL, base_table.row_count);
    owned_ids_out.Allocate(cap * sizeof(uint32_t), state.device_id);
    uint64_t surv = 0ULL;
    CheckTcrStatus(papi.select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(),
                                       base_table.row_count, owned_ids_out.As<uint32_t>(), &surv,
                                       state.device_id),
                   "ChunkedVarcharOps:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    ids_ptr_out = owned_ids_out.As<int32_t>();
    active_rows_out = surv;
}

} // namespace

bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested) {
    bool any_xform = false;
    bool needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive);
    return require_non_shrinking_or_nested ? needs_proactive : any_xform;
}

bool TryEvalChunkedFixedExprOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  TcrDeviceColumn &out_col) {
    if (input.row_count <= kProactiveChunkThreshold ||
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    if (!ExprRefsAnyVarcharStoreRef(input, expr)) {
        return false;
    }
    if (!ExprHasComputedVarcharTransform(expr, /*require_non_shrinking_or_nested=*/true)) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool TryEvalChunkedFixedExprOnGpuFallback(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                          const Expression &expr, ExprLoweringSite site,
                                          TcrDeviceColumn &out_col) {
    if (input.row_count <= kMinChunkRows || expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool IsAggregateEligibleForChunkedVarchar(const TcrExecNode &agg_node,
                                          const std::vector<const TcrExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested) {
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) {
        return false;
    }
    bool found_xform = false;
    for (size_t p = 0u; !found_xform && p < proj_chain.size(); ++p) {
        if (!proj_chain[p]) {
            continue;
        }
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i) {
            if (proj_chain[p]->expressions[i] &&
                ExprHasComputedVarcharTransform(*proj_chain[p]->expressions[i],
                                                require_non_shrinking_or_nested)) {
                found_xform = true;
                break;
            }
        }
    }
    for (size_t k = 0u; !found_xform && k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] &&
            ExprHasComputedVarcharTransform(*agg_node.groups[k], require_non_shrinking_or_nested)) {
            found_xform = true;
        }
    }
    for (size_t a = 0u; !found_xform && a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] &&
            ExprHasComputedVarcharTransform(*agg_node.expressions[a],
                                            require_non_shrinking_or_nested)) {
            found_xform = true;
        }
    }
    return found_xform;
}

bool TryExecuteChunkedVarcharAggregateOnBase(TcrExecRuntimeState &state,
                                             const TcrExecNode &agg_node,
                                             const std::vector<const TcrExecNode *> &proj_chain,
                                             const TcrDeviceTable &base_table,
                                             TcrDeviceTable &out_table) {
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) {
        return false;
    }

    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    // Collect base_table columns referenced by the bottom-most projection (or directly by agg_node).
    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const TcrExecNode *bottom_proj = proj_chain.back();
        for (size_t i = 0u; i < bottom_proj->expressions.size(); ++i) {
            if (bottom_proj->expressions[i]) {
                CollectUsedColsInExpr(base_table, *bottom_proj->expressions[i], used_cols);
            }
        }
    } else {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (agg_node.groups[k]) {
                CollectUsedColsInExpr(base_table, *agg_node.groups[k], used_cols);
            }
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (agg_node.expressions[a]) {
                CollectUsedColsInExpr(base_table, *agg_node.expressions[a], used_cols);
            }
        }
    }

    // Build synthetic partial_agg_node and merge_agg_node.
    TcrExecNode partial_node;
    partial_node.kind = TcrExecNodeKind::AGGREGATE;
    partial_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        partial_node.groups.push_back(agg_node.groups[k]->Copy());
        partial_node.output_types.push_back(agg_node.output_types[k]);
        partial_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    TcrExecNode merge_node;
    merge_node.kind = TcrExecNodeKind::AGGREGATE;
    merge_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        merge_node.groups.push_back(
            make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k));
        merge_node.output_types.push_back(agg_node.output_types[k]);
        merge_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    size_t next_pcol = num_keys;
    std::vector<uint8_t> merge_cast_to_bigint;
    for (size_t a = 0u; a < num_aggs; ++a) {
        const BoundAggregateExpression &orig =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        ChunkAggSpecInfo &info = infos[a];
        if (info.kind == CHUNK_AGG_AVG) {
            // Partial col A: SUM(CAST(child AS DOUBLE)) -> DOUBLE
            unique_ptr<Expression> psum_u = orig.Copy();
            BoundAggregateExpression &psum = psum_u->Cast<BoundAggregateExpression>();
            psum.function.name = "sum";
            psum.return_type = LogicalType::DOUBLE;
            if (psum.children[0]->return_type.id() != LogicalTypeId::DOUBLE) {
                psum.children[0] = BoundCastExpression::AddCastToType(
                    state.exec_ctx.client, std::move(psum.children[0]), LogicalType::DOUBLE);
            }
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(std::move(psum_u));
            partial_node.output_types.push_back(LogicalType::DOUBLE);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            // Partial col B: COUNT(child) -> BIGINT
            unique_ptr<Expression> pcnt_u = orig.Copy();
            BoundAggregateExpression &pcnt = pcnt_u->Cast<BoundAggregateExpression>();
            pcnt.function.name = "count";
            pcnt.return_type = LogicalType::BIGINT;
            info.partial_col_b = next_pcol++;
            partial_node.expressions.push_back(std::move(pcnt_u));
            partial_node.output_types.push_back(LogicalType::BIGINT);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));

            // Merge col A: SUM(partial_sum) -> DOUBLE
            unique_ptr<Expression> msum_u = orig.Copy();
            BoundAggregateExpression &msum = msum_u->Cast<BoundAggregateExpression>();
            msum.function.name = "sum";
            msum.return_type = LogicalType::DOUBLE;
            msum.filter.reset();
            msum.children.clear();
            msum.children.push_back(
                make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, info.partial_col_a));
            merge_node.expressions.push_back(std::move(msum_u));
            merge_node.output_types.push_back(LogicalType::DOUBLE);
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
            merge_cast_to_bigint.push_back(0u);

            // Merge col B: SUM(partial_cnt) -> HUGEINT (cast back to BIGINT after merge)
            unique_ptr<Expression> mcnt_u = orig.Copy();
            BoundAggregateExpression &mcnt = mcnt_u->Cast<BoundAggregateExpression>();
            mcnt.function.name = "sum";
            mcnt.return_type = LogicalType::HUGEINT;
            mcnt.filter.reset();
            mcnt.children.clear();
            mcnt.children.push_back(
                make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, info.partial_col_b));
            merge_node.expressions.push_back(std::move(mcnt_u));
            merge_node.output_types.push_back(LogicalType::HUGEINT);
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));
            merge_cast_to_bigint.push_back(1u);
        } else {
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(orig.Copy());
            partial_node.output_types.push_back(orig.return_type);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            unique_ptr<Expression> m_u = orig.Copy();
            BoundAggregateExpression &m = m_u->Cast<BoundAggregateExpression>();
            m.filter.reset();
            m.children.clear();
            m.children.push_back(
                make_uniq<BoundReferenceExpression>(orig.return_type, info.partial_col_a));
            if (info.kind == CHUNK_AGG_COUNT_LIKE) {
                m.function.name = "sum";
                m.return_type = LogicalType::HUGEINT;
                merge_node.output_types.push_back(LogicalType::HUGEINT);
                merge_cast_to_bigint.push_back(1u);
            } else if (info.kind == CHUNK_AGG_SUM) {
                m.function.name = "sum";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            } else if (info.kind == CHUNK_AGG_MIN) {
                m.function.name = "min";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            } else {
                m.function.name = "max";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            }
            merge_node.expressions.push_back(std::move(m_u));
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
        }
    }

    auto normalize_merged_partial = [&](TcrDeviceTable &merged) {
        for (size_t i = 0u; i < merge_cast_to_bigint.size(); ++i) {
            if (merge_cast_to_bigint[i] != 0u) {
                const size_t col_i = num_keys + i;
                merged.columns[col_i] =
                    CastColumnOnGpu(state, merged.columns[col_i], LogicalType::BIGINT);
            }
        }
        merged.bindings = partial_node.output_bindings;
    };

    TcrDeviceBuffer owned_active_ids;
    const int32_t *d_active_ids = nullptr;
    uint64_t active_rows = 0ULL;
    ExtractActiveIdsOnce(state, base_table, owned_active_ids, d_active_ids, active_rows);

    // Handle 0 active rows cleanly (grouped -> 0 rows; ungrouped -> 1 row of SQL empty defaults).
    if (active_rows == 0ULL) {
        if (num_keys > 0u) {
            out_table = MakeEmptyTableFromSchemaLocal(agg_node.output_types,
                                                      agg_node.output_bindings, state.device_id);
            return true;
        }
        TcrDeviceTable empty_in;
        empty_in.row_count = 0ULL;
        empty_in.device_id = state.device_id;
        empty_in.bindings = base_table.bindings;
        empty_in.columns.reserve(base_table.columns.size());
        for (size_t c = 0u; c < base_table.columns.size(); ++c) {
            empty_in.columns.push_back(AllocateDeviceColumn(
                base_table.columns[c].logical_type, base_table.columns[c].dtype, 0ULL, 0ULL, true,
                state.device_id));
        }
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            empty_in = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u],
                                                      std::move(empty_in));
        }
        out_table = ExecuteAggregateNodeOnTable(state, agg_node, std::move(empty_in));
        return true;
    }

    std::vector<TcrDeviceTable> partials;
    uint64_t partials_vbytes = 0ULL;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, active_rows);

    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        while (true) {
            TcrDeviceTable chunk =
                SliceChunkTableOnGpu(base_table, used_cols, d_active_ids, pos, want,
                                     state.device_id);
            try {
                for (size_t p = proj_chain.size(); p > 0u; --p) {
                    chunk = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u],
                                                           std::move(chunk));
                }
                TcrDeviceTable p_tbl =
                    ExecuteAggregateNodeOnTable(state, partial_node, std::move(chunk));
                if (p_tbl.row_count > 0ULL) {
                    partials_vbytes += TableVarcharBytes(p_tbl);
                    partials.push_back(std::move(p_tbl));
                }
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const TcrFlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }

        // Rolling compaction keeps accumulated partial VARCHAR bytes bounded below 512 MiB.
        if (num_keys > 0u && partials.size() >= 4u &&
            (partials_vbytes >= kRollingMergeVarcharBytes || partials.size() >= 16u)) {
            TcrDeviceTable cat = ConcatTcrTablesOnGpu(
                state, partials, partial_node.output_types, partial_node.output_bindings);
            partials.clear();
            TcrDeviceTable compacted =
                ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
            normalize_merged_partial(compacted);
            partials_vbytes = TableVarcharBytes(compacted);
            partials.push_back(std::move(compacted));
        }
    }

    if (partials.empty()) {
        out_table = MakeEmptyTableFromSchemaLocal(agg_node.output_types, agg_node.output_bindings,
                                                  state.device_id);
        return true;
    }

    TcrDeviceTable merged;
    if (partials.size() == 1u) {
        merged = std::move(partials[0]);
    } else {
        TcrDeviceTable cat = ConcatTcrTablesOnGpu(
            state, partials, partial_node.output_types, partial_node.output_bindings);
        partials.clear();
        merged = ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
        normalize_merged_partial(merged);
    }

    // Assemble final schema matching `agg_node` (recombining decomposed AVG columns if any).
    TcrDeviceTable final_tbl;
    final_tbl.row_count = merged.row_count;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = agg_node.output_bindings;
    final_tbl.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        final_tbl.columns.push_back(std::move(merged.columns[k]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        const ChunkAggSpecInfo &info = infos[a];
        if (info.kind == CHUNK_AGG_AVG) {
            TcrDeviceColumn avg_col = ComputeSafeAvgDivisionOnGpu(
                state, merged.columns[info.partial_col_a], merged.columns[info.partial_col_b]);
            if (avg_col.logical_type != info.final_type) {
                avg_col = CastColumnOnGpu(state, avg_col, info.final_type);
            }
            final_tbl.columns.push_back(std::move(avg_col));
        } else {
            TcrDeviceColumn col = std::move(merged.columns[info.partial_col_a]);
            if (col.logical_type != info.final_type) {
                col = CastColumnOnGpu(state, col, info.final_type);
            }
            final_tbl.columns.push_back(std::move(col));
        }
    }

    out_table = std::move(final_tbl);
    return true;
}

bool TryExecuteChunkedVarcharTopNOnBase(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                                        const std::vector<const TcrExecNode *> &proj_chain,
                                        const TcrDeviceTable &base_table,
                                        TcrDeviceTable &out_table) {
    if (topn_node.kind != TcrExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL) {
        return false;
    }
    const uint64_t off =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    if (lim == 0ULL) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }
    const uint64_t keep_per_chunk =
        (lim <= std::numeric_limits<uint64_t>::max() - off) ? (lim + off) : lim;
    if (keep_per_chunk > 65536ULL) {
        return false;
    }

    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const TcrExecNode *bottom_proj = proj_chain.back();
        for (size_t i = 0u; i < bottom_proj->expressions.size(); ++i) {
            if (bottom_proj->expressions[i]) {
                CollectUsedColsInExpr(base_table, *bottom_proj->expressions[i], used_cols);
            }
        }
    } else {
        std::fill(used_cols.begin(), used_cols.end(), 1u);
    }

    TcrExecNode chunk_topn;
    chunk_topn.kind = TcrExecNodeKind::TOP_N;
    chunk_topn.has_limit = true;
    chunk_topn.limit_val = static_cast<int64_t>(keep_per_chunk);
    chunk_topn.has_offset = false;
    chunk_topn.offset_val = 0LL;
    chunk_topn.output_types = topn_node.output_types;
    chunk_topn.output_bindings = topn_node.output_bindings;
    chunk_topn.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        TcrExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression =
            topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        chunk_topn.orders.push_back(std::move(os));
    }

    TcrDeviceBuffer owned_active_ids;
    const int32_t *d_active_ids = nullptr;
    uint64_t active_rows = 0ULL;
    ExtractActiveIdsOnce(state, base_table, owned_active_ids, d_active_ids, active_rows);
    if (active_rows == 0ULL) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }

    std::vector<TcrDeviceTable> partials;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, active_rows);
    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        while (true) {
            TcrDeviceTable chunk =
                SliceChunkTableOnGpu(base_table, used_cols, d_active_ids, pos, want,
                                     state.device_id);
            try {
                for (size_t p = proj_chain.size(); p > 0u; --p) {
                    chunk = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u],
                                                           std::move(chunk));
                }
                TcrDeviceTable p_top =
                    ExecuteSortOrTopNNodeOnTable(state, chunk_topn, std::move(chunk));
                if (p_top.row_count > 0ULL) {
                    partials.push_back(std::move(p_top));
                }
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const TcrFlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }
    }

    if (partials.empty()) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }
    TcrDeviceTable cat = ConcatTcrTablesOnGpu(state, partials, topn_node.output_types,
                                              topn_node.output_bindings);
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(cat));
    return true;
}

} // namespace tqex
} // namespace duckdb
