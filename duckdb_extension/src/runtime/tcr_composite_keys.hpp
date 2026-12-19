// SPDX-License-Identifier: Apache-2.0
// Exact, order-preserving tuple codes for operators wider than one native
// key descriptor. No relation between codes from *different* calls is implied.
#pragma once

#include "planner/expr_cast_policy.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "duckdb/common/exception.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

// Keep a comparison key separate from the value to return. DuckDB chooses
// comparison semantics per operator: e.g. MIN(interval) uses normalized
// intervals, whereas ARG_MIN(payload, interval) orders the stored fields.
inline TcrDeviceColumn TcrTemporalComparisonKey(TcrExecRuntimeState &state,
                                                const TcrDeviceColumn &col) {
    const LogicalTypeId kind = col.logical_type.id();
    if (kind != LogicalTypeId::INTERVAL && kind != LogicalTypeId::TIME_TZ)
        return ShareTcrColumn(col);
    const bool interval = kind == LogicalTypeId::INTERVAL;
    const LogicalType out_type = interval ? LogicalType::INTERVAL : LogicalType::UBIGINT;
    const auto dtype = interval ? TQEX_TCR_I128 : TQEX_TCR_U64;
    uint64_t key = 0ULL;
    if (!PlanTemporalKey(interval ? "normalized_interval" : "timetz_byte_comparable",
                         kind, out_type.id(), key))
        throw NotImplementedException("Missing temporal comparison key conversion");
    TqexExprProgramDesc prog{};
    prog.num_instructions = 2u;
    prog.output_reg = 1u;
    prog.output_dtype = static_cast<uint8_t>(dtype);
    prog.num_inputs = 1u;
    prog.max_live_regs = 2u;
    if (interval) prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].result_type = static_cast<uint8_t>(col.dtype);
    auto &cast = prog.instructions[1];
    cast.opcode = TQEX_EOP_CAST;
    cast.dst_reg = 1u;
    cast.result_type = prog.output_dtype;
    cast.flags = tqex_expr_cast::kLogicalCast;
    cast.imm_u64 = key;
    return RunCompiledProgramOnGpu(state, prog, std::vector<const TcrDeviceColumn *>(1u, &col),
                                   out_type);
}

// Compute the rank of one contiguous run. Only materialize a single
// descriptor's worth of child keys before reducing them. Bitwise signatures
// are never substituted for equality or ordering.
template <class ColumnAt, class FlagsAt>
TcrDeviceColumn RankCompositeSpan(TcrExecRuntimeState &state, uint64_t rows,
                                  size_t first, size_t count,
                                  const ColumnAt &column_at, const FlagsAt &flags_at) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (!count) throw InternalException("Cannot rank an empty key tuple");
    if (rows > std::numeric_limits<uint32_t>::max())
        throw NotImplementedException("Composite key input exceeds native row-id capacity");
    if (!rows)
        return AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 0ULL, 0ULL, false, state.device_id);
    const CompositeKeyLayout layout(count);
    TcrDeviceTable block;
    block.device_id = state.device_id;
    block.row_count = rows;
    block.columns.reserve(layout.Size());
    TqexTcrWindowSpec spec{};
    spec.func_kind = TQEX_WIN_DENSE_RANK;
    spec.frame_kind = TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT;
    spec.num_order_keys = static_cast<uint32_t>(layout.Size());
    for (uint32_t k = 0; k < spec.num_order_keys; ++k) {
        const size_t from = first + layout.Begin(k);
        const size_t width = layout.Width(k);
        auto col = width == 1u ? column_at(from)
                               : RankCompositeSpan(state, rows, from, width, column_at, flags_at);
        CheckNonBinaryCollationInTypeOrThrow(col.logical_type);
        if (col.row_count != rows) throw InternalException("Composite key row counts do not match");
        block.columns.push_back(std::move(col));
        spec.order_col_idxs[k] = k;
        spec.order_flags[k] = layout.Flags(k, flags_at(from));
    }
    EnsureTableFlatOnGpu(block, state.device_id);
    std::vector<TqexTcrColumnView> views;
    const auto table = block.BuildTableDesc(views);
    auto ranks = AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, rows, 0ULL, false, state.device_id);
    auto result = ranks.MakeMutableView();
    DispatchTcrWindow(table, spec, result, state.device_id);
    // Key construction belongs to the caller's operator, not a SQL window.
    state.RecordKernelLaunch(1ULL);
    if (result.row_count != rows || result.has_nulls)
        throw InternalException("Composite key ranking returned an invalid column");
    return ranks;
}

// Consumers with multiple ordered slots can execute the final pass directly.
template <class ColumnAt, class FlagsAt>
TcrDeviceColumn ProjectCompositeKey(TcrExecRuntimeState &state, uint64_t rows,
                                    const CompositeKeyLayout &layout, size_t slot,
                                    const ColumnAt &column_at, const FlagsAt &flags_at) {
    const size_t from = layout.Begin(slot), width = layout.Width(slot);
    if (width == 1u) return column_at(from);
    return RankCompositeSpan(state, rows, from, width, column_at, flags_at);
}

// Single-code consumers (hash grouping, DISTINCT, sets) still get one exact,
// non-null rank. Concatenate both relations before ranking join/set keys.
inline TcrDeviceColumn RankCompositeKeys(TcrExecRuntimeState &state,
                                         const std::vector<TcrDeviceColumn> &cols,
                                         const std::vector<uint32_t> &order_flags) {
    if (cols.empty() || (!order_flags.empty() && order_flags.size() != cols.size()))
        throw InternalException("Composite key column and order counts do not match");
    const uint64_t rows = cols.front().row_count;
    const uint32_t allowed = TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_LAST;
    for (size_t k = 0; k < cols.size(); ++k) {
        CheckNonBinaryCollationInTypeOrThrow(cols[k].logical_type);
        if (cols[k].row_count != rows || (!order_flags.empty() && (order_flags[k] & ~allowed)))
            throw InternalException("Invalid composite key shape or ordering");
    }
    auto column_at = [&](size_t k) -> TcrDeviceColumn { return ShareTcrColumn(cols[k]); };
    auto flags_at = [&](size_t k) -> uint32_t {
        return order_flags.empty() ? TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST : order_flags[k];
    };
    return RankCompositeSpan(state, rows, 0, cols.size(), column_at, flags_at);
}

// Flat sort/TopN keys use the same layout as windows. The original payload
// table remains owned by the caller until the final gather.
inline void CompactWideSortKeys(TcrExecRuntimeState &state, TcrDeviceTable &keys,
                                std::vector<TqexSortKeySpec> &specs) {
    if (specs.size() <= TQEX_SORT_V2_MAX_KEYS) return;
    const CompositeKeyLayout layout(specs.size(), TQEX_SORT_V2_MAX_KEYS);
    for (const auto &key : specs) {
        if (key.col_idx >= keys.columns.size() || key.use_exact_lex_dict || key.collation_is_non_binary)
            throw NotImplementedException("Wide sorting requires binary, materializable keys");
        CheckNonBinaryCollationInTypeOrThrow(keys.columns[key.col_idx].logical_type);
    }
    auto column_at = [&](size_t k) -> TcrDeviceColumn { return ShareTcrColumn(keys.columns[specs[k].col_idx]); };
    auto flags_at = [&](size_t k) -> uint32_t { return specs[k].order_flags; };
    std::vector<TcrDeviceColumn> projected;
    std::vector<TqexSortKeySpec> reduced(layout.Size());
    projected.reserve(layout.Size());
    for (size_t slot = 0; slot < layout.Size(); ++slot) {
        projected.push_back(ProjectCompositeKey(state, keys.row_count, layout, slot, column_at, flags_at));
        reduced[slot].col_idx = static_cast<uint32_t>(slot);
        reduced[slot].order_flags = layout.Flags(slot, flags_at(layout.Begin(slot)));
    }
    keys.columns = std::move(projected);
    specs = std::move(reduced);
}

} // namespace tqex
} // namespace duckdb
