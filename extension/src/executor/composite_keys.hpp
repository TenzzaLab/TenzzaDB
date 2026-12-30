// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Overflow-safe two-field composite key packing changes: MITNAR-1.0, TenzzaLab 2026.
// Exact, order-preserving tuple codes for operators wider than one native
// key descriptor. No relation between codes from *different* calls is implied.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

// Keep a comparison key separate from the value to return. DuckDB chooses
// comparison semantics per operator: e.g. MIN(interval) uses normalized
// intervals, whereas ARG_MIN(payload, interval) orders the stored fields.
inline DeviceColumn MakeTemporalComparisonKey(ExecRuntimeState &state, const DeviceColumn &col) {
    const LogicalTypeId kind = col.logical_type.id();
    if (kind != LogicalTypeId::INTERVAL && kind != LogicalTypeId::TIME_TZ) return ShareColumn(col);
    const bool interval = (kind == LogicalTypeId::INTERVAL);
    const LogicalType out_type = interval ? LogicalType::INTERVAL : LogicalType::UBIGINT;
    const uint8_t dtype = interval ? static_cast<uint8_t>(TENZZA_DTYPE_I128) : static_cast<uint8_t>(TENZZA_DTYPE_U64);
    if (col.row_count == 0ULL) {
        return AllocateDeviceColumn(out_type, static_cast<TenzzaDType>(dtype), 0ULL, 0ULL,
                                    col.has_nulls, state.device_id);
    }
    uint64_t key = 0ULL;
    if (!PlanTemporalKey(interval ? "normalized_interval" : "timetz_byte_comparable", kind, out_type.id(), key))
        throw NotImplementedException("Missing temporal comparison key conversion");
    gpu_micro::GpuProg p; const uint8_t r0 = p.In(col);
    return p.Run(state, p.Cast(r0, dtype, expr_cast::kLogicalCast, key), dtype, out_type);
}

template <class ColumnAt, class FlagsAt>
DeviceColumn RankCompositeSpan(ExecRuntimeState &state, uint64_t rows, size_t first, size_t count,
                               const ColumnAt &column_at, const FlagsAt &flags_at) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (!count) throw InternalException("Cannot rank an empty key tuple");
    if (rows > std::numeric_limits<uint32_t>::max()) throw NotImplementedException("Composite key input exceeds native row-id capacity");
    if (!rows) return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
    const CompositeKeyLayout layout(count);
    DeviceTable block; block.device_id = state.device_id; block.row_count = rows; block.columns.reserve(layout.Size());
    TenzzaWindowSpec spec{};
    spec.func_kind = TENZZA_WIN_DENSE_RANK;
    spec.frame_kind = TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT;
    spec.num_order_keys = static_cast<uint32_t>(layout.Size());
    for (uint32_t k = 0; k < spec.num_order_keys; ++k) {
        const size_t from = first + layout.Begin(k), width = layout.Width(k);
        auto col = (width == 1u) ? column_at(from) : RankCompositeSpan(state, rows, from, width, column_at, flags_at);
        CheckNonBinaryCollationInTypeOrThrow(col.logical_type);
        if (col.IsNativeNested()) col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
        if (col.row_count != rows) throw InternalException("Composite key row counts do not match");
        block.columns.push_back(std::move(col));
        spec.order_col_idxs[k] = k;
        spec.order_flags[k] = layout.Flags(k, flags_at(from));
    }
    EnsureTableFlatOnGpu(block, state.device_id);
    std::vector<TenzzaColumnView> views;
    const auto table = block.BuildTableDesc(views);
    auto ranks = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, rows, 0ULL, false, state.device_id);
    auto result = ranks.MakeMutableView();
    DispatchWindow(table, spec, result, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (result.row_count != rows || result.has_nulls) throw InternalException("Composite key ranking returned an invalid column");
    return ranks;
}

template <class ColumnAt, class FlagsAt>
DeviceColumn ProjectCompositeKey(ExecRuntimeState &state, uint64_t rows, const CompositeKeyLayout &layout,
                                 size_t slot, const ColumnAt &column_at, const FlagsAt &flags_at) {
    const size_t from = layout.Begin(slot), width = layout.Width(slot);
    return (width == 1u) ? column_at(from) : RankCompositeSpan(state, rows, from, width, column_at, flags_at);
}

inline DeviceColumn RankCompositeKeys(ExecRuntimeState &state, const std::vector<DeviceColumn> &cols,
                                      const std::vector<uint32_t> &order_flags) {
    if (cols.empty() || (!order_flags.empty() && order_flags.size() != cols.size()))
        throw InternalException("Composite key column and order counts do not match");
    const uint64_t rows = cols.front().row_count;
    const uint32_t allowed = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST;
    for (size_t k = 0; k < cols.size(); ++k) {
        CheckNonBinaryCollationInTypeOrThrow(cols[k].logical_type);
        if (cols[k].row_count != rows || (!order_flags.empty() && (order_flags[k] & ~allowed)))
            throw InternalException("Invalid composite key shape or ordering");
    }
    auto col_at = [&](size_t k) -> DeviceColumn { return ShareColumn(cols[k]); };
    auto fl_at = [&](size_t k) -> uint32_t { return order_flags.empty() ? (TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST) : order_flags[k]; };
    return RankCompositeSpan(state, rows, 0, cols.size(), col_at, fl_at);
}

inline void PackAdjacentNarrowSortKeys(ExecRuntimeState &state, DeviceTable &keys, std::vector<TenzzaSortKeySpec> &specs) {
    if (specs.size() <= TENZZA_SORT_MAX_KEYS) return;
    auto kbits = [&](size_t idx, bool &sgn) -> uint8_t {
        if (idx >= specs.size() || specs[idx].col_idx >= keys.columns.size() || specs[idx].use_exact_lex_dict || specs[idx].collation_is_non_binary) return 0u;
        const DeviceColumn &c = keys.columns[specs[idx].col_idx]; sgn = (c.dtype == TENZZA_DTYPE_I8 || c.dtype == TENZZA_DTYPE_I16 || c.dtype == TENZZA_DTYPE_I32);
        if (c.IsNativeNested() || c.logical_type.id() == LogicalTypeId::SQLNULL) return 0u;
        return (c.dtype == TENZZA_DTYPE_BOOL) ? 1u : ((c.dtype == TENZZA_DTYPE_I8 || c.dtype == TENZZA_DTYPE_U8) ? 8u : ((c.dtype == TENZZA_DTYPE_I16 || c.dtype == TENZZA_DTYPE_U16) ? 16u : ((c.dtype == TENZZA_DTYPE_I32 || c.dtype == TENZZA_DTYPE_U32) ? 32u : 0u)));
    };
    std::vector<DeviceColumn> oc; std::vector<TenzzaSortKeySpec> os; oc.reserve(specs.size()); os.reserve(specs.size());
    for (size_t i = 0u; i < specs.size();) {
        bool sgn = false; const uint8_t vb = kbits(i, sgn); uint32_t sum = vb ? (vb + (keys.columns[specs[i].col_idx].has_nulls ? 1u : 0u)) : 0u; size_t j = i + 1u;
        for (; vb && j < specs.size() && (j - i) < 4u; ++j) {
            bool ns = false; const uint8_t nvb = kbits(j, ns); const uint32_t nb = nvb ? (nvb + (keys.columns[specs[j].col_idx].has_nulls ? 1u : 0u)) : 65u;
            if (!nvb || sum + nb > 64u) break; else sum += nb;
        }
        if (j - i < 2u) { TenzzaSortKeySpec sp = specs[i]; sp.col_idx = static_cast<uint32_t>(oc.size()); oc.push_back(ShareColumn(keys.columns[specs[i].col_idx])); os.push_back(sp); ++i; continue; }
        DeviceColumn pk = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, 0ULL, 0ULL, false, state.device_id);
        if (keys.row_count > 0ULL) {
            gpu_micro::GpuProg p; uint8_t acc = 0xFFu, ti = 0xFFu, uu = 0xFFu, nn = 0xFFu, cm = 0xFFu, cx = 0xFFu;
            for (size_t k = i; k < j; ++k) {
                const DeviceColumn &c = keys.columns[specs[k].col_idx]; bool ks = false; const uint8_t kvb = kbits(k, ks);
                const uint64_t m = (1ULL << kvb) - 1ULL, fl = (ks ? (1ULL << (kvb - 1u)) : 0ULL) ^ ((specs[k].order_flags & TENZZA_ORDER_DESC) ? m : 0ULL);
                const uint8_t r = p.In(c); ti = p.Cast(r, TENZZA_DTYPE_I64, 0u, 0ULL, ti); cm = p.I64(static_cast<int64_t>(m), cm);
                p.Bin(TENZZA_EOP_BIT_AND, ti, cm, TENZZA_DTYPE_I64, 0u, 0u, ti); uu = p.Cast(ti, TENZZA_DTYPE_U64, 0u, 0ULL, uu);
                if (fl) { cx = p.U64(fl, cx); p.Bin(TENZZA_EOP_BIT_XOR, uu, cx, TENZZA_DTYPE_U64, 0u, 0u, uu); }
                if (c.has_nulls) { nn = p.Un(TENZZA_EOP_IS_NOT_NULL, r, TENZZA_DTYPE_BOOL, 0LL, 0u, nn); cx = p.U64(1ULL << kvb, cx); if (specs[k].order_flags & TENZZA_ORDER_NULLS_LAST) p.Sel(nn, uu, cx, TENZZA_DTYPE_U64, uu); else { p.Bin(TENZZA_EOP_BIT_OR, uu, cx, TENZZA_DTYPE_U64, 0u, 0u, uu); cx = p.U64(0ULL, cx); p.Sel(nn, uu, cx, TENZZA_DTYPE_U64, uu); } }
                if (acc == 0xFFu) { acc = uu; uu = 0xFFu; } else { cx = p.U64(static_cast<uint64_t>(kvb) + (c.has_nulls ? 1ULL : 0ULL), cx); p.Bin(TENZZA_EOP_BIT_SHL, acc, cx, TENZZA_DTYPE_U64, 0u, 0u, acc); p.Bin(TENZZA_EOP_BIT_OR, acc, uu, TENZZA_DTYPE_U64, 0u, 0u, acc); }
            }
            pk = p.Run(state, acc, TENZZA_DTYPE_U64, LogicalType::UBIGINT, true); pk.has_nulls = false; pk.valid_bits.Reset();
        }
        TenzzaSortKeySpec sp{}; sp.col_idx = static_cast<uint32_t>(oc.size()); sp.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST; oc.push_back(std::move(pk)); os.push_back(sp); i = j;
    }
    keys.columns = std::move(oc); specs = std::move(os);
}
inline bool SelectPrefixTopKSurvivors(ExecRuntimeState &state, const DeviceTable &p_tbl, const std::vector<TenzzaSortKeySpec> &p_specs,
                                      const DeviceBuffer &d_top_ids, uint64_t tk, uint64_t safe_cap, DeviceBuffer &surv_out, uint64_t &surv_cnt_out) {
    const PrimitivesApiTable &papi = GetPrimitivesApi(); const int32_t dev = state.device_id;
    if (!papi.HasCorePrimitives() || !tk || p_specs.empty() || tk > p_tbl.row_count) return false;
    vector<LogicalType> btypes; DeviceTable btbl; btbl.row_count = 1ULL; btbl.device_id = dev;
    for (size_t k = 0u; k < p_specs.size(); ++k) { const DeviceColumn &c = p_tbl.columns[p_specs[k].col_idx]; if (c.IsNativeNested()) return false; btypes.push_back(c.logical_type); btbl.columns.push_back(GatherColumn(c, d_top_ids.As<int32_t>() + (tk - 1ULL), 1ULL, false, dev)); }
    ColumnDataCollection bcoll(state.exec_ctx.client, btypes); DownloadTableToCollection(state.exec_ctx.client, btbl, dev, bcoll);
    DataChunk bchk; bcoll.InitializeScanChunk(bchk); bcoll.FetchChunk(0, bchk); if (bchk.size() != 1) return false;
    std::vector<DeviceBuffer> chunks; std::vector<uint64_t> cns; uint64_t keep = 0ULL, eq_n = p_tbl.row_count; DeviceBuffer eq_ids; bool eq_all = true;
    auto push = [&](DeviceBuffer &&b, uint64_t n) -> bool { if (!n) return true; keep += n; if (keep > safe_cap) return false; chunks.push_back(std::move(b)); cns.push_back(n); return true; };
    auto sel_map = [&](DeviceColumn &m, DeviceBuffer &o, uint64_t &on) {
        gpu_micro::EnsureFlatIfRef(m, dev); DeviceBuffer loc(std::max<uint64_t>(1ULL, eq_n) * sizeof(uint32_t), dev); on = 0ULL;
        CheckPrimStatus(papi.select_nonzero(m.data.As<uint8_t>(), m.has_nulls ? m.valid_bits.As<uint64_t>() : nullptr, eq_n, loc.As<uint32_t>(), &on, dev), "PrefixTopK:sel"); state.RecordKernelLaunch(1ULL);
        o = !on ? DeviceBuffer() : (eq_all ? std::move(loc) : std::move(GatherColumn(gpu_micro::WrapI32Buf(eq_ids.Share(), eq_n, dev), loc.As<int32_t>(), on, false, dev).data));
    };
    try {
        for (size_t k = 0u; k < p_specs.size() && eq_n > 0ULL; ++k) {
            const DeviceColumn &sc = p_tbl.columns[p_specs[k].col_idx]; DeviceColumn ck = eq_all ? ShareColumn(sc) : GatherColumn(sc, eq_ids.As<int32_t>(), eq_n, false, dev);
            const bool desc = (p_specs[k].order_flags & TENZZA_ORDER_DESC) != 0u, nl = (p_specs[k].order_flags & TENZZA_ORDER_NULLS_LAST) != 0u;
            const Value bv = bchk.GetValue(k, 0); if (!bv.IsNull() && bv.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(bv).size() > 200u) return false;
            if (ck.logical_type.id() == LogicalTypeId::SQLNULL) { if (k + 1u == p_specs.size()) { if (!push(eq_all ? MakeArangeI32OnGpu(0LL, eq_n, dev) : std::move(eq_ids), eq_n)) return false; eq_n = 0ULL; } continue; }
            DeviceTable st; st.row_count = eq_n; st.device_id = dev; st.columns.push_back(ShareColumn(ck)); DeviceColumn is_lt, is_eq; bool has_lt = false;
            auto eval_op = [&](ExpressionType et) { BoundOperatorExpression e(et, LogicalType::BOOLEAN); e.children.push_back(make_uniq<BoundReferenceExpression>(ck.logical_type, 0)); return EvaluateExprOnGpu(state, st, e, ExprLoweringSite::PROJECTION); };
            auto eval_cmp = [&](ExpressionType et) { BoundComparisonExpression e(et, make_uniq<BoundReferenceExpression>(ck.logical_type, 0), make_uniq<BoundConstantExpression>(bv)); return EvaluateExprOnGpu(state, st, e, ExprLoweringSite::PROJECTION); };
            if (bv.IsNull()) { if (!ck.has_nulls) { if (nl && !push(eq_all ? MakeArangeI32OnGpu(0LL, eq_n, dev) : std::move(eq_ids), eq_n)) return false; eq_n = 0ULL; break; } is_eq = eval_op(ExpressionType::OPERATOR_IS_NULL); if (nl) { is_lt = eval_op(ExpressionType::OPERATOR_IS_NOT_NULL); has_lt = true; } }
            else { is_eq = eval_cmp(ExpressionType::COMPARE_EQUAL); is_lt = eval_cmp(desc ? ExpressionType::COMPARE_GREATERTHAN : ExpressionType::COMPARE_LESSTHAN); has_lt = true; if (ck.has_nulls && !nl) is_lt = gpu_micro::EvalConstOrCastOp(state, is_lt, TENZZA_EOP_COALESCE, TENZZA_DTYPE_BOOL, 1LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN, true); }
            if (has_lt) { DeviceBuffer lti; uint64_t ltn = 0ULL; sel_map(is_lt, lti, ltn); if (!push(std::move(lti), ltn)) return false; }
            DeviceBuffer eqi; uint64_t eqn = 0ULL; sel_map(is_eq, eqi, eqn);
            if (k + 1u == p_specs.size()) { if (!push(std::move(eqi), eqn)) return false; eq_n = 0ULL; } else { eq_ids = std::move(eqi); eq_n = eqn; eq_all = false; }
        }
    } catch (const NotImplementedException &) { return false; }
    if (keep < tk || keep > safe_cap) return false;
    if (chunks.size() == 1u) { surv_out = std::move(chunks[0]); surv_cnt_out = keep; return true; }
    surv_out.Allocate(keep * sizeof(uint32_t), dev); uint64_t pos = 0ULL;
    for (size_t i = 0u; i < chunks.size(); ++i) { CheckPrimStatus(DeviceMemcpyD2D(papi, surv_out.As<uint32_t>() + pos, chunks[i].Data(), cns[i] * sizeof(uint32_t), dev), "PrefixTopK:cat"); pos += cns[i]; }
    surv_cnt_out = keep; return true;
}

inline void CompactWideSortKeys(ExecRuntimeState &state, DeviceTable &keys, std::vector<TenzzaSortKeySpec> &specs) {
    PackAdjacentNarrowSortKeys(state, keys, specs);
    if (specs.size() <= TENZZA_SORT_MAX_KEYS) return;
    const CompositeKeyLayout layout(specs.size(), TENZZA_SORT_MAX_KEYS);
    for (const auto &key : specs) {
        if (key.col_idx >= keys.columns.size() || key.use_exact_lex_dict || key.collation_is_non_binary)
            throw NotImplementedException("Wide sorting requires binary, materializable keys");
        CheckNonBinaryCollationInTypeOrThrow(keys.columns[key.col_idx].logical_type);
    }
    auto col_at = [&](size_t k) -> DeviceColumn { return ShareColumn(keys.columns[specs[k].col_idx]); };
    auto fl_at = [&](size_t k) -> uint32_t { return specs[k].order_flags; };
    std::vector<DeviceColumn> projected; std::vector<TenzzaSortKeySpec> reduced(layout.Size());
    projected.reserve(layout.Size());
    for (size_t slot = 0; slot < layout.Size(); ++slot) {
        projected.push_back(ProjectCompositeKey(state, keys.row_count, layout, slot, col_at, fl_at));
        reduced[slot].col_idx = static_cast<uint32_t>(slot);
        reduced[slot].order_flags = layout.Flags(slot, fl_at(layout.Begin(slot)));
    }
    keys.columns = std::move(projected); specs = std::move(reduced);
}

inline uint8_t GetTwoFieldPackBitsForColumn(const DeviceColumn &col) {
    switch (col.logical_type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::USMALLINT:
        return (col.dtype == TENZZA_DTYPE_BOOL || col.dtype == TENZZA_DTYPE_I8 ||
                col.dtype == TENZZA_DTYPE_U8 || col.dtype == TENZZA_DTYPE_I16 ||
                col.dtype == TENZZA_DTYPE_U16) ? 16u : 0u;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return (col.dtype == TENZZA_DTYPE_I32 || col.dtype == TENZZA_DTYPE_U32) ? 32u : 0u;
    default:
        return 0u;
    }
}

// Deterministic, overflow-safe, null-bit-preserving 2-field composite key encoder.
// Precondition (verified statically by planner): bits0, bits1 in {16, 32} and
// (bits0 + 1) + (bits1 + 1) <= 64, i.e. (16, 16), (32, 16), or (16, 32).
// Masks in I64 before casting to U64 so negative I8/I16/I32/DATE values never overflow.
inline DeviceColumn PackTwoFieldCompositeKeyToU64OnGpu(ExecRuntimeState &state,
                                                       const DeviceColumn &c0,
                                                       const DeviceColumn &c1,
                                                       uint8_t bits0, uint8_t bits1) {
    if (c0.row_count != c1.row_count) {
        throw InternalException("[OWNER:PLANNER_LOWER] PackedTwoFieldSinglePass field row count mismatch");
    }
    if ((bits0 != 16u && bits0 != 32u) || (bits1 != 16u && bits1 != 32u) ||
        static_cast<uint32_t>(bits0) + 1u + static_cast<uint32_t>(bits1) + 1u > 64u) {
        throw InternalException("[OWNER:PLANNER_LOWER] PackedTwoFieldSinglePass invalid bit layout (%u, %u)",
                                static_cast<unsigned>(bits0), static_cast<unsigned>(bits1));
    }
    const uint8_t actual0 = GetTwoFieldPackBitsForColumn(c0);
    const uint8_t actual1 = GetTwoFieldPackBitsForColumn(c1);
    if (actual0 == 0u || actual1 == 0u || actual0 > bits0 || actual1 > bits1) {
        throw InternalException("[OWNER:PLANNER_LOWER] PackedTwoFieldSinglePass field type mismatch");
    }
    if (c0.row_count == 0ULL) {
        return AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, 0ULL, 0ULL, false, state.device_id);
    }
    gpu_micro::GpuProg p;
    const uint8_t r0 = p.In(c0);
    const uint8_t r1 = p.In(c1);
    const uint8_t zero = p.U64(0ULL);
    const uint8_t sh = p.U64(static_cast<uint64_t>(bits1) + 1ULL);
    const uint8_t m_i64 = p.I64((bits0 == 16u) ? 0xFFFFLL : 0xFFFFFFFFLL);
    const uint8_t vb_u64 = p.U64((bits0 == 16u) ? 0x10000ULL : 0x100000000ULL);
    const uint8_t tmp_i64 = p.Cast(r0, TENZZA_DTYPE_I64);
    p.Bin(TENZZA_EOP_BIT_AND, tmp_i64, m_i64, TENZZA_DTYPE_I64, 0u, 0u, tmp_i64);
    const uint8_t e0 = p.Cast(tmp_i64, TENZZA_DTYPE_U64);
    p.Bin(TENZZA_EOP_BIT_OR, e0, vb_u64, TENZZA_DTYPE_U64, 0u, 0u, e0);
    const uint8_t nn = p.Un(TENZZA_EOP_IS_NOT_NULL, r0, TENZZA_DTYPE_BOOL);
    p.Sel(nn, e0, zero, TENZZA_DTYPE_U64, e0);
    p.Bin(TENZZA_EOP_BIT_SHL, e0, sh, TENZZA_DTYPE_U64, 0u, 0u, e0);
    if (bits1 != bits0) {
        p.I64((bits1 == 16u) ? 0xFFFFLL : 0xFFFFFFFFLL, m_i64);
        p.U64((bits1 == 16u) ? 0x10000ULL : 0x100000000ULL, vb_u64);
    }
    p.Cast(r1, TENZZA_DTYPE_I64, 0u, 0ULL, tmp_i64);
    p.Bin(TENZZA_EOP_BIT_AND, tmp_i64, m_i64, TENZZA_DTYPE_I64, 0u, 0u, tmp_i64);
    const uint8_t e1 = p.Cast(tmp_i64, TENZZA_DTYPE_U64);
    p.Bin(TENZZA_EOP_BIT_OR, e1, vb_u64, TENZZA_DTYPE_U64, 0u, 0u, e1);
    p.Un(TENZZA_EOP_IS_NOT_NULL, r1, TENZZA_DTYPE_BOOL, 0LL, 0u, nn);
    p.Sel(nn, e1, zero, TENZZA_DTYPE_U64, e1);
    p.Bin(TENZZA_EOP_BIT_OR, e0, e1, TENZZA_DTYPE_U64, 0u, 0u, e0);
    DeviceColumn packed = p.Run(state, e0, TENZZA_DTYPE_U64, LogicalType::UBIGINT, true);
    packed.has_nulls = false;
    packed.valid_bits.Reset();
    return packed;
}

inline bool PackTwoFieldStructToU64OnGpu(ExecRuntimeState &state, const DeviceColumn &c0,
                                         const DeviceColumn &c1, DeviceColumn &packed_out) {
    const uint8_t bits0 = GetTwoFieldPackBitsForColumn(c0);
    const uint8_t bits1 = GetTwoFieldPackBitsForColumn(c1);
    if (bits0 == 0u || bits1 == 0u || c0.row_count != c1.row_count) return false;
    if (static_cast<uint32_t>(bits0) + 1u + static_cast<uint32_t>(bits1) + 1u <= 64u) {
        packed_out = PackTwoFieldCompositeKeyToU64OnGpu(state, c0, c1, bits0, bits1);
        return true;
    }
    if (c0.has_nulls || c1.has_nulls) return false;
    if (c0.row_count == 0ULL) {
        packed_out = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, 0ULL, 0ULL, false, state.device_id);
        return true;
    }
    gpu_micro::GpuProg p;
    const uint8_t r0 = p.In(c0);
    const uint8_t r1 = p.In(c1);
    const uint8_t m32 = p.I64(0xFFFFFFFFLL);
    const uint8_t sh = p.U64(32ULL);
    const uint8_t t0 = p.Cast(r0, TENZZA_DTYPE_I64);
    p.Bin(TENZZA_EOP_BIT_AND, t0, m32, TENZZA_DTYPE_I64, 0u, 0u, t0);
    const uint8_t u0 = p.Cast(t0, TENZZA_DTYPE_U64);
    p.Bin(TENZZA_EOP_BIT_SHL, u0, sh, TENZZA_DTYPE_U64, 0u, 0u, u0);
    p.Cast(r1, TENZZA_DTYPE_I64, 0u, 0ULL, t0);
    p.Bin(TENZZA_EOP_BIT_AND, t0, m32, TENZZA_DTYPE_I64, 0u, 0u, t0);
    const uint8_t u1 = p.Cast(t0, TENZZA_DTYPE_U64);
    p.Bin(TENZZA_EOP_BIT_OR, u0, u1, TENZZA_DTYPE_U64, 0u, 0u, u0);
    packed_out = p.Run(state, u0, TENZZA_DTYPE_U64, LogicalType::UBIGINT, true);
    packed_out.has_nulls = false;
    packed_out.valid_bits.Reset();
    return true;
}

// Shared NULL-safe hash-join + histogram_scatter dense-GID mapper used by both
// composite hash grouping and `AssignDenseGroupIdsOnGpu`.
inline bool HashJoinScatterGroupIds(ExecRuntimeState &st, const std::vector<DeviceColumn> &norm,
                                    const DeviceBuffer &d_rep, uint64_t rows, uint64_t num_grps,
                                    DeviceColumn &gid_out) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const size_t K = norm.size();
    std::vector<DeviceColumn> bcols; std::vector<TenzzaColumnView> bv, pv;
    bcols.reserve(K); bv.reserve(K); pv.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        DeviceColumn bc = GatherColumn(norm[k], d_rep.As<int32_t>(), num_grps, false, st.device_id);
        if (bc.IsIndexedStoreRef() && !bc.CanUseIndexedFlexStr()) EnsureFlatOnGpu(bc, st.device_id);
        bv.push_back(bc.MakeViewAllowIndexed()); bcols.push_back(std::move(bc));
        pv.push_back(norm[k].MakeViewAllowIndexed());
    }
    TenzzaTableDesc bd{}, pd{}; bd.num_cols = pd.num_cols = static_cast<uint32_t>(K);
    bd.row_count = num_grps; bd.cols = bv.data(); pd.row_count = rows; pd.cols = pv.data();
    std::vector<TenzzaJoinKeySpec> jk(K);
    for (size_t k = 0u; k < K; ++k) {
        jk[k] = TenzzaJoinKeySpec{}; jk[k].build_col_idx = jk[k].probe_col_idx = static_cast<uint32_t>(k);
        jk[k].is_not_distinct_from = 1u; jk[k].cmp_op = TENZZA_JOIN_CMP_EQ;
    }
    TenzzaJoinPlanDesc jp{}; jp.join_kind = TENZZA_JOIN_INNER;
    jp.variant_hint = (st.EffectiveExecutionTier() == ExecutionTier::Tier1Base)
                          ? TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE
                          : TENZZA_JOIN_VARIANT_AUTO;
    jp.num_keys = static_cast<uint32_t>(K);
    jp.is_not_distinct_from_mask = (K < 32u) ? ((1u << K) - 1u) : 0xFFFFFFFFu;
    jp.max_output_pairs = rows; jp.keys = jk.data();
    DeviceBuffer dp(rows * sizeof(int32_t), st.device_id), db(rows * sizeof(int32_t), st.device_id);
    TenzzaJoinResultDesc jr{}; jr.capacity_pairs = rows;
    jr.d_probe_row_ids_out = dp.As<int32_t>(); jr.d_build_row_ids_out = db.As<int32_t>();
    const int32_t jrc = api.join_core_eval(&bd, &pd, &jp, &jr, st.device_id);
    if (jrc == TENZZA_ERR_CANCELLED) throw InterruptException();
    if (jrc != TENZZA_JOIN_OK || jr.out_match_count != rows) return false;
    st.RecordKernelLaunch(1ULL);
    DeviceColumn gids = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, rows, 0ULL, false, st.device_id);
    CheckPrimStatus(papi.device_memset(gids.data.Data(), 0, rows * sizeof(int64_t), st.device_id), "HashScatter:zero");
    TenzzaColumnView wv{}; wv.d_data = db.Data(); wv.row_count = rows; wv.dtype = TENZZA_DTYPE_I32; wv.storage_kind = TENZZA_STORAGE_FLAT;
    TenzzaColumnView dv = gids.MakeMutableView();
    if (papi.histogram_scatter(dp.As<uint32_t>(), &wv, rows, static_cast<uint32_t>(rows), &dv, st.device_id) != TENZZA_PRIM_OK) return false;
    st.RecordKernelLaunch(1ULL); gids.has_nulls = false; gid_out = std::move(gids);
    return true;
}

inline bool AssignChunkGroupIdsHash(ExecRuntimeState &state, const std::vector<DeviceColumn> &chunk_cols,
                                    uint64_t rows, DeviceColumn &gid_out) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasGroupedAgg() || !api.HasHashJoin() || !papi.HasCorePrimitives() ||
        chunk_cols.empty() || chunk_cols.size() > TENZZA_AGG_MAX_KEYS ||
        rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (rows == 0ULL) { gid_out = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id); return true; }

    const size_t K = chunk_cols.size();
    std::vector<DeviceColumn> norm_cols; std::vector<TenzzaColumnView> work_views;
    norm_cols.reserve(K); work_views.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        const DeviceColumn &c = chunk_cols[k];
        if (c.IsNativeNested()) norm_cols.push_back(EncodeNativeNestedSortKeyOnGpu(c, state.device_id));
        else if (c.IsTransientDict() && !c.dict_is_canonical) norm_cols.push_back(CanonicalizeTransientDictOnGpu(c, state.device_id));
        else if (c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) norm_cols.push_back(MaterializeStoreRefToFlatOnGpu(c, state.device_id));
        else norm_cols.push_back(ShareColumn(c));
        work_views.push_back(norm_cols.back().MakeViewAllowIndexed());
    }
    TenzzaTableDesc work_desc{}; work_desc.num_cols = static_cast<uint32_t>(K); work_desc.row_count = rows; work_desc.cols = work_views.data();
    std::vector<TenzzaAggKeySpec> key_specs(K);
    for (size_t k = 0u; k < K; ++k) { key_specs[k] = TenzzaAggKeySpec{}; key_specs[k].col_idx = static_cast<uint32_t>(k); }
    TenzzaAggSpec agg_spec{}; agg_spec.agg_op = TENZZA_AGG_OP_COUNT_STAR;
    TenzzaAggPlanDesc plan{};
    plan.variant_hint = (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base)
                            ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH
                            : TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(K);
    plan.num_aggs = 1u; plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); plan.keys = key_specs.data(); plan.aggs = &agg_spec;

    uint64_t cap = std::max<uint64_t>(std::min<uint64_t>(rows, 64ULL), std::min<uint64_t>(rows, 262144ULL));
    DeviceBuffer d_rep; uint64_t num_groups = 0ULL; bool ok = false;
    for (int att = 0; att < 10; ++att) {
        DeviceColumn dummy = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true, state.device_id);
        TenzzaColumnView av = dummy.MakeMutableView();
        d_rep.Allocate(cap * sizeof(uint32_t), state.device_id);
        TenzzaAggResultDesc res{}; res.capacity_groups = cap; res.d_rep_row_ids_out = d_rep.As<uint32_t>(); res.out_agg_cols = &av;
        const int32_t rc = api.agg_eval(&work_desc, &plan, &res, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && cap < rows) {
            const uint64_t nxt = std::min<uint64_t>(rows, std::max<uint64_t>(cap * 4ULL, res.out_num_groups));
            if (nxt > cap) { cap = nxt; continue; }
            return false;
        }
        if (rc != TENZZA_AGG_OK) return false;
        state.RecordKernelLaunch(1ULL); num_groups = res.out_num_groups; ok = true; break;
    }
    if (!ok || num_groups == 0ULL) return false;
    if (num_groups == 1ULL) { gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, rows, state.device_id); return true; }
    return HashJoinScatterGroupIds(state, norm_cols, d_rep, rows, num_groups, gid_out);
}

inline DeviceColumn AssignCompositeGroupIdsHash(ExecRuntimeState &state, const std::vector<DeviceColumn> &cols) {
    if (cols.empty()) throw InternalException("Cannot hash-encode an empty composite key tuple");
    const uint64_t rows = cols.front().row_count;
    for (size_t k = 0u; k < cols.size(); ++k) {
        CheckNonBinaryCollationInTypeOrThrow(cols[k].logical_type);
        if (cols[k].row_count != rows) throw InternalException("Composite key row counts do not match");
    }
    if (rows == 0ULL) return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
    if (rows == 1ULL) return MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, 1ULL, state.device_id);
    std::vector<DeviceColumn> cur; cur.reserve(cols.size());
    for (size_t k = 0u; k < cols.size(); ++k) cur.push_back(ShareColumn(cols[k]));
    const size_t kChunkMax = static_cast<size_t>(TENZZA_AGG_MAX_KEYS);
    bool produced = false;
    while (cur.size() > 1u || !produced) {
        std::vector<DeviceColumn> next; next.reserve((cur.size() + kChunkMax - 1u) / kChunkMax);
        for (size_t off = 0u; off < cur.size(); off += kChunkMax) {
            const size_t len = std::min<size_t>(kChunkMax, cur.size() - off);
            if (len == 1u && cur.size() > 1u) { next.push_back(std::move(cur[off])); continue; }
            std::vector<DeviceColumn> chunk; chunk.reserve(len);
            for (size_t i = 0u; i < len; ++i) chunk.push_back(std::move(cur[off + i]));
            DeviceColumn gid;
            if (!AssignChunkGroupIdsHash(state, chunk, rows, gid)) return RankCompositeKeys(state, cols, {});
            next.push_back(std::move(gid));
        }
        cur = std::move(next); produced = true;
    }
    return std::move(cur[0]);
}

inline bool TypeHasTemporalKeyLeaf(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::TIME_TZ:
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return TypeHasTemporalKeyLeaf(ListType::GetChildType(t));
    case LogicalTypeId::ARRAY:
        return TypeHasTemporalKeyLeaf(ArrayType::GetChildType(t));
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(t);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (TypeHasTemporalKeyLeaf(fields[i].second)) return true;
        }
        return false;
    }
    default:
        return false;
    }
}

inline bool CanGpuNormalizeTemporalType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::TIME_TZ:
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return !TypeHasTemporalKeyLeaf(ListType::GetChildType(t));
    case LogicalTypeId::ARRAY:
        return !TypeHasTemporalKeyLeaf(ArrayType::GetChildType(t));
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(t);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (!CanGpuNormalizeTemporalType(fields[i].second)) return false;
        }
        return true;
    }
    default:
        return true;
    }
}

inline DeviceColumn NormalizeCompositeDistinctFieldOnGpu(ExecRuntimeState &state,
                                                         const DeviceColumn &col);

inline DeviceColumn EncodeNormalizedStructDistinctKeyOnGpu(ExecRuntimeState &state,
                                                           const DeviceColumn &col) {
    if (col.logical_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(LogicalType::BIGINT, col.row_count, state.device_id);
    }
    if (!col.IsNativeNested() || col.logical_type.id() != LogicalTypeId::STRUCT) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Expected native nested STRUCT for normalized composite distinct key");
    }
    if (col.row_count == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL,
                                    col.has_nulls, state.device_id);
    }
    std::vector<DeviceColumn> norm_children;
    norm_children.reserve(col.nested_children.size());
    for (size_t i = 0u; i < col.nested_children.size(); ++i) {
        norm_children.push_back(NormalizeCompositeDistinctFieldOnGpu(state, col.nested_children[i]));
    }
    DeviceColumn gid = norm_children.empty()
                           ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT,
                                                     col.row_count, state.device_id)
                           : RankCompositeKeys(state, norm_children, {});
    if (col.has_nulls && col.ValidBitsPtr() != nullptr) {
        gid.has_nulls = true;
        if (!col.valid_bits.Empty()) {
            gid.valid_bits = col.valid_bits.Share();
        } else {
            gid.borrowed_valid_bits = col.borrowed_valid_bits;
        }
    }
    return gid;
}

inline DeviceColumn NormalizeCompositeDistinctFieldOnGpu(ExecRuntimeState &state,
                                                         const DeviceColumn &col) {
    const LogicalTypeId id = col.logical_type.id();
    if (id == LogicalTypeId::INTERVAL || id == LogicalTypeId::TIME_TZ) {
        return MakeTemporalComparisonKey(state, col);
    }
    if (col.IsNativeNested() && id == LogicalTypeId::STRUCT &&
        TypeHasTemporalKeyLeaf(col.logical_type)) {
        return EncodeNormalizedStructDistinctKeyOnGpu(state, col);
    }
    return ShareColumn(col);
}

inline bool EvalCompositeDistinctArgOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &val_expr, DeviceColumn &encoded_out) {
    std::vector<const Expression *> fields;
    if (!MatchRowStructPackExpr(val_expr, fields)) {
        if (val_expr.return_type.id() == LogicalTypeId::STRUCT &&
            TypeHasTemporalKeyLeaf(val_expr.return_type) &&
            CanGpuNormalizeTemporalType(val_expr.return_type)) {
            DeviceColumn scol = EvaluateExprOnGpu(state, input, val_expr, ExprLoweringSite::AGG_INPUT);
            encoded_out = EncodeNormalizedStructDistinctKeyOnGpu(state, scol);
            return true;
        }
        return false;
    }
    std::vector<DeviceColumn> fcols; fcols.reserve(fields.size());
    for (size_t i = 0u; i < fields.size(); ++i) {
        DeviceColumn fc = EvaluateExprOnGpu(state, input, *fields[i], ExprLoweringSite::AGG_INPUT);
        fcols.push_back(NormalizeCompositeDistinctFieldOnGpu(state, fc));
    }
    if (fcols.size() == 2u && PackTwoFieldStructToU64OnGpu(state, fcols[0], fcols[1], encoded_out)) return true;
    encoded_out = AssignCompositeGroupIdsHash(state, fcols);
    return true;
}

struct TinyHostRollupAggSpec {
    int32_t orig_op, rollup_op0;
    size_t partial_idx0, partial_idx1;
    bool has_second_partial;
    uint8_t decimal_post_scale;
    LogicalType return_type;
};

template <typename KeyT>
inline bool FinishTinyRollupOnHost(ExecRuntimeState &state, const DeviceTable &finest_tbl, size_t k_finest,
                                   size_t total_groups, const std::unordered_map<KeyT, size_t> &finest_group_pos,
                                   const vector<GroupingSet> &eff_sets, const std::vector<TinyHostRollupAggSpec> &specs,
                                   const std::vector<std::vector<int64_t>> &gfunc_vals,
                                   const vector<LogicalType> &output_types, const vector<ColumnBinding> &output_bindings,
                                   DeviceTable &out_table) {
    if (finest_tbl.row_count == 0ULL || finest_tbl.row_count > 4096ULL || eff_sets.size() < 2u) return false;
    for (size_t k = 0u; k < k_finest; ++k) {
        const LogicalTypeId kid = finest_tbl.columns[k].logical_type.id();
        if (kid != LogicalTypeId::BOOLEAN && kid != LogicalTypeId::TINYINT && kid != LogicalTypeId::SMALLINT &&
            kid != LogicalTypeId::INTEGER && kid != LogicalTypeId::BIGINT && kid != LogicalTypeId::UTINYINT &&
            kid != LogicalTypeId::USMALLINT && kid != LogicalTypeId::UINTEGER && kid != LogicalTypeId::UBIGINT &&
            kid != LogicalTypeId::DATE && kid != LogicalTypeId::TIMESTAMP && kid != LogicalTypeId::VARCHAR) return false;
    }
    const size_t A = specs.size();
    for (size_t a = 0u; a < A; ++a) {
        const int32_t op = specs[a].orig_op;
        if ((op != TENZZA_AGG_OP_COUNT_STAR && op != TENZZA_AGG_OP_COUNT && op != TENZZA_AGG_OP_SUM_I128 &&
             op != TENZZA_AGG_OP_SUM_F64 && op != TENZZA_AGG_OP_AVG && op != TENZZA_AGG_OP_MIN &&
             op != TENZZA_AGG_OP_MAX) || specs[a].return_type.id() == LogicalTypeId::DECIMAL) return false;
    }
    vector<LogicalType> ft_types; ft_types.reserve(finest_tbl.columns.size());
    for (size_t c = 0u; c < finest_tbl.columns.size(); ++c) ft_types.push_back(finest_tbl.columns[c].logical_type);
    ColumnDataCollection ft_coll(state.exec_ctx.client, ft_types);
    DownloadTableToCollection(state.exec_ctx.client, finest_tbl, state.device_id, ft_coll);
    const size_t nrows = static_cast<size_t>(finest_tbl.row_count);
    std::vector<std::vector<Value>> fvals(nrows, std::vector<Value>(ft_types.size()));
    size_t ridx = 0u;
    for (auto &chk : ft_coll.Chunks())
        for (idx_t r = 0; r < chk.size() && ridx < nrows; ++r, ++ridx)
            for (size_t c = 0u; c < ft_types.size(); ++c) fvals[ridx][c] = chk.GetValue(c, r);

    struct Cell { hugeint_t i128, cnt; double f64; Value mm; bool seen; Cell() : i128(0), cnt(0), f64(0.0), seen(false) {} };
    ColumnDataCollection out_coll(state.exec_ctx.client, output_types);
    ColumnDataAppendState astate; out_coll.InitializeAppend(astate);
    DataChunk out_chk; out_chk.Initialize(Allocator::DefaultAllocator(), output_types);
    idx_t out_n = 0;
    auto flush_chk = [&]() {
        if (out_n == 0) return;
        out_chk.SetCardinality(out_n); out_coll.Append(astate, out_chk); out_chk.Reset(); out_n = 0;
    };
    const size_t F = gfunc_vals.empty() ? 0u : gfunc_vals[0].size();
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> act(gset.begin(), gset.end()); std::sort(act.begin(), act.end());
        std::unordered_map<std::string, size_t> gmap; std::vector<size_t> rep_row; std::vector<std::vector<Cell>> accs;
        for (size_t r = 0u; r < nrows; ++r) {
            std::string skey;
            for (size_t k = 0u; k < act.size(); ++k) {
                const Value &kv = fvals[r][finest_group_pos.at(static_cast<size_t>(act[k]))];
                if (kv.IsNull()) { skey.push_back('\x00'); continue; }
                const std::string sv = kv.ToString(); const uint32_t sl = static_cast<uint32_t>(sv.size());
                skey.push_back('\x01'); skey.append(reinterpret_cast<const char *>(&sl), sizeof(sl)); skey.append(sv);
            }
            auto it_g = gmap.find(skey);
            size_t gid = (it_g == gmap.end()) ? rep_row.size() : it_g->second;
            if (it_g == gmap.end()) { gmap[skey] = gid; rep_row.push_back(r); accs.push_back(std::vector<Cell>(A)); }
            for (size_t a = 0u; a < A; ++a) {
                const TinyHostRollupAggSpec &sp = specs[a]; Cell &c = accs[gid][a];
                const Value &v0 = fvals[r][k_finest + sp.partial_idx0];
                if (!v0.IsNull()) {
                    if (sp.rollup_op0 == TENZZA_AGG_OP_SUM_I128) {
                        if (!Hugeint::TryAddInPlace(c.i128, v0.DefaultCastAs(LogicalType::HUGEINT).GetValue<hugeint_t>())) return false;
                    } else if (sp.rollup_op0 == TENZZA_AGG_OP_SUM_F64) c.f64 += v0.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                    else if (sp.rollup_op0 == TENZZA_AGG_OP_MIN) { if (!c.seen || v0 < c.mm) c.mm = v0; }
                    else if (sp.rollup_op0 == TENZZA_AGG_OP_MAX) { if (!c.seen || v0 > c.mm) c.mm = v0; }
                    c.seen = true;
                }
                if (sp.has_second_partial) {
                    const Value &v1 = fvals[r][k_finest + sp.partial_idx1];
                    if (!v1.IsNull() && !Hugeint::TryAddInPlace(c.cnt, v1.DefaultCastAs(LogicalType::HUGEINT).GetValue<hugeint_t>())) return false;
                }
            }
        }
        for (size_t gid = 0u; gid < rep_row.size(); ++gid) {
            if (out_n == STANDARD_VECTOR_SIZE) flush_chk();
            for (idx_t g = 0; g < total_groups; ++g)
                out_chk.SetValue(g, out_n, gset.count(g) ? fvals[rep_row[gid]][finest_group_pos.at(static_cast<size_t>(g))] : Value(output_types[g]));
            for (size_t a = 0u; a < A; ++a) {
                const TinyHostRollupAggSpec &sp = specs[a]; const Cell &c = accs[gid][a]; Value ov(sp.return_type);
                if (sp.orig_op == TENZZA_AGG_OP_COUNT_STAR || sp.orig_op == TENZZA_AGG_OP_COUNT)
                    ov = Value::HUGEINT(c.seen ? c.i128 : hugeint_t(0)).DefaultCastAs(sp.return_type);
                else if (sp.orig_op == TENZZA_AGG_OP_AVG && c.cnt > hugeint_t(0)) {
                    double av = ((sp.rollup_op0 == TENZZA_AGG_OP_SUM_I128) ? Hugeint::Cast<double>(c.i128) : c.f64) / Hugeint::Cast<double>(c.cnt);
                    if (sp.decimal_post_scale > 0u) av /= std::pow(10.0, static_cast<double>(sp.decimal_post_scale));
                    ov = Value::DOUBLE(av).DefaultCastAs(sp.return_type);
                } else if (c.seen && sp.orig_op != TENZZA_AGG_OP_AVG) {
                    ov = (sp.rollup_op0 == TENZZA_AGG_OP_SUM_I128) ? Value::HUGEINT(c.i128).DefaultCastAs(sp.return_type)
                       : ((sp.rollup_op0 == TENZZA_AGG_OP_SUM_F64) ? Value::DOUBLE(c.f64).DefaultCastAs(sp.return_type) : c.mm.DefaultCastAs(sp.return_type));
                }
                out_chk.SetValue(total_groups + a, out_n, ov);
            }
            for (size_t f = 0u; f < F; ++f)
                out_chk.SetValue(total_groups + A + f, out_n, Value::BIGINT(gfunc_vals[s][f]).DefaultCastAs(output_types[total_groups + A + f]));
            ++out_n;
        }
    }
    flush_chk();
    out_table = UploadCollectionToTable(out_coll, output_bindings, state.device_id);
    return true;
}

} // namespace tenzza
} // namespace duckdb
