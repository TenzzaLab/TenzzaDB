// SPDX-License-Identifier: Apache-2.0
// Exact, order-preserving tuple codes for operators wider than one native
// key descriptor. No relation between codes from *different* calls is implied.
#pragma once

#include "planner/expr_cast_policy.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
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

// Packs two fixed integer/date/bool columns into a single non-null U64 column on GPU in 1 pass
// for exact single-pass COUNT(DISTINCT (a, b)) with DuckDB NULL semantics (row(NULL, NULL) is
// non-null and distinct from row(0, 0)):
//  - Non-null <=32-bit ints/dates/bools: (u64(u32(a)) << 32) | u64(u32(b))
//  - Nullable <=16-bit ints/bools: each side encoded in 17 bits ((valid << 16) | (val & 0xFFFF)).
inline bool TryPackTwoFieldStructToU64OnGpu(TcrExecRuntimeState &state,
                                            const TcrDeviceColumn &c0,
                                            const TcrDeviceColumn &c1,
                                            TcrDeviceColumn &packed_out) {
    auto is_pack_u32 = [](const TcrDeviceColumn &col, bool &is_le16_out) -> bool {
        is_le16_out = false;
        const LogicalTypeId lid = col.logical_type.id();
        if (lid == LogicalTypeId::DECIMAL || lid == LogicalTypeId::FLOAT ||
            lid == LogicalTypeId::DOUBLE || lid == LogicalTypeId::VARCHAR ||
            lid == LogicalTypeId::INTERVAL || lid == LogicalTypeId::TIME_TZ) {
            return false;
        }
        switch (col.dtype) {
        case TQEX_TCR_BOOL:
        case TQEX_TCR_I8:
        case TQEX_TCR_U8:
        case TQEX_TCR_I16:
        case TQEX_TCR_U16:
            is_le16_out = true;
            return true;
        case TQEX_TCR_I32:
        case TQEX_TCR_U32:
            return true;
        default:
            return false;
        }
    };
    bool le16_0 = false;
    bool le16_1 = false;
    if (!is_pack_u32(c0, le16_0) || !is_pack_u32(c1, le16_1) || c0.row_count != c1.row_count) {
        return false;
    }
    const bool both_non_null = !c0.has_nulls && !c1.has_nulls;
    const bool both_le16 = le16_0 && le16_1;
    if (!both_non_null && !both_le16) {
        return false;
    }
    if (c0.row_count == 0ULL) {
        packed_out = AllocateDeviceColumn(LogicalType::UBIGINT, TQEX_TCR_U64, 0ULL, 0ULL, false,
                                          state.device_id);
        return true;
    }

    auto set_ins = [](TqexExprInstr &ins, uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1,
                      uint8_t s2, uint8_t dt, int64_t imm = 0LL) {
        std::memset(&ins, 0, sizeof(ins));
        ins.opcode = op;
        ins.dst_reg = dst;
        ins.src0_reg = s0;
        ins.src1_reg = s1;
        ins.src2_reg = s2;
        ins.result_type = dt;
        ins.imm_i64 = imm;
    };

    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TQEX_TCR_U64;
    prog.num_inputs = 2u;

    uint16_t pc = 0u;
    set_ins(prog.instructions[pc++], TQEX_EOP_COLUMN, 0u, 0u, 0u, 0u, static_cast<uint8_t>(c0.dtype));
    set_ins(prog.instructions[pc++], TQEX_EOP_COLUMN, 1u, 1u, 0u, 0u, static_cast<uint8_t>(c1.dtype));
    set_ins(prog.instructions[pc++], TQEX_EOP_CAST, 2u, 0u, 0u, 0u, TQEX_TCR_U64);
    set_ins(prog.instructions[pc++], TQEX_EOP_CAST, 3u, 1u, 0u, 0u, TQEX_TCR_U64);

    if (both_non_null) {
        set_ins(prog.instructions[pc++], TQEX_EOP_CONSTANT, 4u, 0u, 0u, 0u, TQEX_TCR_U64,
                static_cast<int64_t>(0xFFFFFFFFULL));
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_AND, 2u, 2u, 4u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_AND, 3u, 3u, 4u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_CONSTANT, 5u, 0u, 0u, 0u, TQEX_TCR_U64, 32LL);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_SHL, 2u, 2u, 5u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_OR, 6u, 2u, 3u, 0u, TQEX_TCR_U64);
        prog.num_instructions = pc;
        prog.output_reg = 6u;
        prog.max_live_regs = 7u;
    } else {
        set_ins(prog.instructions[pc++], TQEX_EOP_CONSTANT, 4u, 0u, 0u, 0u, TQEX_TCR_U64, 0xFFFFLL);
        set_ins(prog.instructions[pc++], TQEX_EOP_CONSTANT, 5u, 0u, 0u, 0u, TQEX_TCR_U64, 0x10000LL);
        set_ins(prog.instructions[pc++], TQEX_EOP_CONSTANT, 6u, 0u, 0u, 0u, TQEX_TCR_U64, 0LL);
        set_ins(prog.instructions[pc++], TQEX_EOP_IS_NOT_NULL, 7u, 0u, 0u, 0u, TQEX_TCR_BOOL);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_AND, 2u, 2u, 4u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_OR, 2u, 2u, 5u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_CASE_WHEN, 8u, 7u, 2u, 6u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_IS_NOT_NULL, 9u, 1u, 0u, 0u, TQEX_TCR_BOOL);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_AND, 3u, 3u, 4u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_OR, 3u, 3u, 5u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_CASE_WHEN, 10u, 9u, 3u, 6u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_CONSTANT, 11u, 0u, 0u, 0u, TQEX_TCR_U64, 32LL);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_SHL, 8u, 8u, 11u, 0u, TQEX_TCR_U64);
        set_ins(prog.instructions[pc++], TQEX_EOP_BIT_OR, 12u, 8u, 10u, 0u, TQEX_TCR_U64);
        prog.num_instructions = pc;
        prog.output_reg = 12u;
        prog.max_live_regs = 13u;
    }

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&c0);
    ins.push_back(&c1);
    packed_out = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::UBIGINT);
    packed_out.has_nulls = false;
    return true;
}

// Single-chunk (1..TQEX_GROUPED_AGG_MAX_KEYS) hash-based exact group-ID assignment.
// Preserves StoreRef VARCHARs without sorting or eager full-table flattening.
inline bool TryAssignChunkGroupIdsHash(TcrExecRuntimeState &state,
                                       const std::vector<TcrDeviceColumn> &chunk_cols,
                                       uint64_t rows, TcrDeviceColumn &gid_out) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    if (!api.HasGroupedAggV2() || !api.HasHashJoinV2() || !papi.HasCorePrimitives() ||
        chunk_cols.empty() || chunk_cols.size() > TQEX_GROUPED_AGG_MAX_KEYS ||
        rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    if (rows == 0ULL) {
        gid_out = AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 0ULL, 0ULL, false,
                                       state.device_id);
        return true;
    }

    const size_t K = chunk_cols.size();
    std::vector<TcrDeviceColumn> mat_holders;
    mat_holders.reserve(K);
    std::vector<TqexTcrColumnView> work_views;
    work_views.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        const TcrDeviceColumn &c = chunk_cols[k];
        if (c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) {
            mat_holders.push_back(MaterializeStoreRefToFlatOnGpu(c, state.device_id));
            work_views.push_back(mat_holders.back().MakeView());
        } else {
            work_views.push_back(c.MakeViewAllowIndexed());
        }
    }

    TqexTcrTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(K);
    work_desc.row_count = rows;
    work_desc.cols = &work_views[0];

    std::vector<TqexGroupKeySpec> key_specs(K);
    for (size_t k = 0u; k < K; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TqexGroupKeySpec));
        key_specs[k].col_idx = static_cast<uint32_t>(k);
    }
    TqexGroupAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    agg_spec.agg_op = TQEX_GAGG_OP_COUNT_STAR;

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TQEX_GAGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(K);
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = &key_specs[0];
    plan.aggs = &agg_spec;

    uint64_t cap_groups = std::min<uint64_t>(rows, 262144ULL);
    if (cap_groups < 64ULL) cap_groups = std::min<uint64_t>(rows, 64ULL);
    TcrDeviceBuffer d_rep_ids;
    uint64_t num_groups = 0ULL;
    bool agg_ok = false;
    for (int attempt = 0; attempt < 10; ++attempt) {
        TcrDeviceColumn dummy_cnt = AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64,
                                                         cap_groups, 0ULL, true, state.device_id);
        TqexTcrColumnView agg_v = dummy_cnt.MakeMutableView();
        d_rep_ids.Allocate(cap_groups * sizeof(uint32_t), state.device_id);

        TqexGroupAggResultDesc res;
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap_groups;
        res.d_rep_row_ids_out = d_rep_ids.As<uint32_t>();
        res.out_key_cols = nullptr;
        res.out_agg_cols = &agg_v;

        const int32_t rc = api.grouped_agg_v2_eval(&work_desc, &plan, &res, state.device_id);
        if (rc == TQEX_GAGG_ERR_BUFFER_TOO_SMALL && cap_groups < rows) {
            const uint64_t next_cap =
                std::min<uint64_t>(rows, std::max<uint64_t>(cap_groups * 4ULL, res.out_num_groups));
            if (next_cap > cap_groups) {
                cap_groups = next_cap;
                continue;
            }
            return false;
        }
        if (rc != TQEX_GAGG_OK) {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        num_groups = res.out_num_groups;
        agg_ok = true;
        break;
    }
    if (!agg_ok || num_groups == 0ULL) {
        return false;
    }
    if (num_groups == 1ULL) {
        gid_out = MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, rows,
                                          state.device_id);
        return true;
    }

    std::vector<TcrDeviceColumn> build_cols;
    build_cols.reserve(K);
    std::vector<TqexTcrColumnView> build_views;
    build_views.reserve(K);
    for (size_t k = 0u; k < K; ++k) {
        TcrDeviceColumn bcol = GatherTcrColumn(chunk_cols[k], d_rep_ids.As<int32_t>(), num_groups,
                                               false, state.device_id);
        if (bcol.IsIndexedStoreRef() && !bcol.CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(bcol, state.device_id);
        }
        build_views.push_back(bcol.MakeViewAllowIndexed());
        build_cols.push_back(std::move(bcol));
    }

    TqexTcrTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(K);
    build_desc.row_count = num_groups;
    build_desc.cols = &build_views[0];

    std::vector<TqexJoinKeySpec> jkeys(K);
    for (size_t k = 0u; k < K; ++k) {
        std::memset(&jkeys[k], 0, sizeof(TqexJoinKeySpec));
        jkeys[k].build_col_idx = static_cast<uint32_t>(k);
        jkeys[k].probe_col_idx = static_cast<uint32_t>(k);
        jkeys[k].is_not_distinct_from = 1u;
        jkeys[k].cmp_op = TQEX_JOIN_CMP_EQ;
    }
    TqexJoinPlanDesc jplan;
    std::memset(&jplan, 0, sizeof(jplan));
    jplan.join_kind = TQEX_JOIN_INNER;
    jplan.variant_hint = TQEX_JOIN_VARIANT_AUTO;
    jplan.num_keys = static_cast<uint32_t>(K);
    jplan.is_not_distinct_from_mask = (K < 32u) ? ((1u << K) - 1u) : 0xFFFFFFFFu;
    jplan.max_output_pairs = rows;
    jplan.keys = &jkeys[0];

    TcrDeviceBuffer d_probe_ids(rows * sizeof(int32_t), state.device_id);
    TcrDeviceBuffer d_build_ids(rows * sizeof(int32_t), state.device_id);
    TqexJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.capacity_pairs = rows;
    jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
    jres.d_build_row_ids_out = d_build_ids.As<int32_t>();

    const int32_t jrc =
        api.hash_join_v2_core_eval(&build_desc, &work_desc, &jplan, &jres, state.device_id);
    if (jrc != TQEX_JOIN_OK || jres.out_match_count != rows) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);

    TcrDeviceColumn gids = AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, rows, 0ULL,
                                                false, state.device_id);
    CheckTcrStatus(papi.device_memset(gids.data.Data(), 0, rows * sizeof(int64_t), state.device_id),
                   "AssignCompositeGroupIdsHash:zero_gids");
    TqexTcrColumnView wt_view;
    std::memset(&wt_view, 0, sizeof(wt_view));
    wt_view.data = d_build_ids.Data();
    wt_view.row_count = rows;
    wt_view.dtype = TQEX_TCR_I32;
    wt_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
    TqexTcrColumnView dst_view = gids.MakeMutableView();
    const int32_t src = papi.histogram_scatter(
        d_probe_ids.As<uint32_t>(), &wt_view, rows, static_cast<uint32_t>(rows), &dst_view,
        state.device_id);
    if (src != TQEX_TCR_OK) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    gids.has_nulls = false;
    gid_out = std::move(gids);
    return true;
}

// Unordered hash-based exact composite group IDs for equality-only consumers (GROUP BY >16 keys,
// DISTINCT >16 keys). Reduces in <=16-key chunks using grouped_agg_v2 + NULL-safe HashJoinV2 without
// sorting or eager full-table flattening of StoreRef VARCHAR columns.
inline TcrDeviceColumn AssignCompositeGroupIdsHash(TcrExecRuntimeState &state,
                                                   const std::vector<TcrDeviceColumn> &cols) {
    if (cols.empty()) {
        throw InternalException("Cannot hash-encode an empty composite key tuple");
    }
    const uint64_t rows = cols.front().row_count;
    for (size_t k = 0u; k < cols.size(); ++k) {
        CheckNonBinaryCollationInTypeOrThrow(cols[k].logical_type);
        if (cols[k].row_count != rows) {
            throw InternalException("Composite key row counts do not match");
        }
    }
    if (rows == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 0ULL, 0ULL, false,
                                    state.device_id);
    }
    if (rows == 1ULL) {
        return MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, 1ULL,
                                       state.device_id);
    }

    std::vector<TcrDeviceColumn> cur;
    cur.reserve(cols.size());
    for (size_t k = 0u; k < cols.size(); ++k) {
        cur.push_back(ShareTcrColumn(cols[k]));
    }

    const size_t kChunkMax = static_cast<size_t>(TQEX_GROUPED_AGG_MAX_KEYS);
    bool produced_gid = false;
    while (cur.size() > 1u || !produced_gid) {
        std::vector<TcrDeviceColumn> next;
        next.reserve((cur.size() + kChunkMax - 1u) / kChunkMax);
        for (size_t off = 0u; off < cur.size(); off += kChunkMax) {
            const size_t len = std::min<size_t>(kChunkMax, cur.size() - off);
            if (len == 1u && cur.size() > 1u) {
                next.push_back(std::move(cur[off]));
                continue;
            }
            std::vector<TcrDeviceColumn> chunk;
            chunk.reserve(len);
            for (size_t i = 0u; i < len; ++i) {
                chunk.push_back(std::move(cur[off + i]));
            }
            TcrDeviceColumn gid_col;
            if (!TryAssignChunkGroupIdsHash(state, chunk, rows, gid_col)) {
                return RankCompositeKeys(state, cols, {});
            }
            next.push_back(std::move(gid_col));
        }
        cur = std::move(next);
        produced_gid = true;
    }
    return std::move(cur[0]);
}

// Detects `row(a, b, ...)` / `struct_pack(a, b, ...)` returning STRUCT with m >= 2 non-nested
// TCR-supported fields, and encodes it into a single non-null U64 (2-field fast pack) or dense
// non-null BIGINT composite hash ID on GPU for exact COUNT(DISTINCT (a, b, ...)).
inline bool TryMatchRowStructPackExpr(const Expression &expr,
                                      std::vector<const Expression *> &fields_out) {
    fields_out.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        expr.return_type.id() != LogicalTypeId::STRUCT) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string fn_name = StringUtil::Lower(fn.function.name);
    if ((fn_name != "row" && fn_name != "struct_pack") || fn.children.size() < 2u) {
        return false;
    }
    fields_out.reserve(fn.children.size());
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        CheckNonBinaryCollationOrThrow(*fn.children[i]);
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(fn.children[i]->return_type, dt)) {
            return false;
        }
        fields_out.push_back(fn.children[i].get());
    }
    return true;
}

inline bool TryEvalCompositeDistinctArgOnGpu(TcrExecRuntimeState &state,
                                             const TcrDeviceTable &input,
                                             const Expression &val_expr,
                                             TcrDeviceColumn &encoded_out) {
    std::vector<const Expression *> fields;
    if (!TryMatchRowStructPackExpr(val_expr, fields)) {
        return false;
    }
    std::vector<TcrDeviceColumn> fcols;
    fcols.reserve(fields.size());
    for (size_t i = 0u; i < fields.size(); ++i) {
        TcrDeviceColumn fc = EvaluateExprOnGpu(state, input, *fields[i], ExprLoweringSite::AGG_INPUT);
        fcols.push_back(TcrTemporalComparisonKey(state, fc));
    }
    if (fcols.size() == 2u && TryPackTwoFieldStructToU64OnGpu(state, fcols[0], fcols[1], encoded_out)) {
        return true;
    }
    encoded_out = AssignCompositeGroupIdsHash(state, fcols);
    return true;
}

struct TinyHostRollupAggSpec {
    int32_t orig_op;
    int32_t rollup_op0;
    size_t partial_idx0;
    size_t partial_idx1;
    bool has_second_partial;
    uint8_t decimal_post_scale;
    LogicalType return_type;
};

// Computes all coarser ROLLUP/CUBE/GROUPING SETS in <0.1ms on host when the finest grouping set
// has <= 4096 rows, eliminating 20+ tiny synchronous GPU launches & concatenations.
inline bool TryFinishTinyRollupOnHost(TcrExecRuntimeState &state, const TcrDeviceTable &finest_tbl,
                                      size_t k_finest, size_t total_groups,
                                      const std::unordered_map<size_t, size_t> &finest_group_pos,
                                      const vector<GroupingSet> &eff_sets,
                                      const std::vector<TinyHostRollupAggSpec> &specs,
                                      const std::vector<std::vector<int64_t>> &gfunc_vals,
                                      const vector<LogicalType> &output_types,
                                      const vector<ColumnBinding> &output_bindings,
                                      TcrDeviceTable &out_table) {
    if (finest_tbl.row_count == 0ULL || finest_tbl.row_count > 4096ULL || eff_sets.size() < 2u) {
        return false;
    }
    for (size_t k = 0u; k < k_finest; ++k) {
        const LogicalTypeId kid = finest_tbl.columns[k].logical_type.id();
        if (kid != LogicalTypeId::BOOLEAN && kid != LogicalTypeId::TINYINT &&
            kid != LogicalTypeId::SMALLINT && kid != LogicalTypeId::INTEGER &&
            kid != LogicalTypeId::BIGINT && kid != LogicalTypeId::UTINYINT &&
            kid != LogicalTypeId::USMALLINT && kid != LogicalTypeId::UINTEGER &&
            kid != LogicalTypeId::UBIGINT && kid != LogicalTypeId::DATE &&
            kid != LogicalTypeId::TIMESTAMP && kid != LogicalTypeId::VARCHAR) {
            return false;
        }
    }
    const size_t A = specs.size();
    for (size_t a = 0u; a < A; ++a) {
        const int32_t op = specs[a].orig_op;
        if ((op != TQEX_GAGG_OP_COUNT_STAR && op != TQEX_GAGG_OP_COUNT &&
             op != TQEX_GAGG_OP_SUM_I128 && op != TQEX_GAGG_OP_SUM_F64 &&
             op != TQEX_GAGG_OP_AVG && op != TQEX_GAGG_OP_MIN && op != TQEX_GAGG_OP_MAX) ||
            specs[a].return_type.id() == LogicalTypeId::DECIMAL) {
            return false;
        }
    }

    vector<LogicalType> ft_types;
    ft_types.reserve(finest_tbl.columns.size());
    for (size_t c = 0u; c < finest_tbl.columns.size(); ++c) {
        ft_types.push_back(finest_tbl.columns[c].logical_type);
    }
    ColumnDataCollection ft_coll(state.exec_ctx.client, ft_types);
    DownloadTcrTableToCollection(state.exec_ctx.client, finest_tbl, state.device_id, ft_coll);
    const size_t nrows = static_cast<size_t>(finest_tbl.row_count);
    std::vector<std::vector<Value>> fvals(nrows, std::vector<Value>(ft_types.size()));
    size_t ridx = 0u;
    for (auto &chk : ft_coll.Chunks()) {
        for (idx_t r = 0; r < chk.size() && ridx < nrows; ++r, ++ridx) {
            for (size_t c = 0u; c < ft_types.size(); ++c) {
                fvals[ridx][c] = chk.GetValue(c, r);
            }
        }
    }

    struct HostAggCell {
        hugeint_t i128;
        hugeint_t cnt;
        double f64;
        Value mm;
        bool seen;
        HostAggCell() : i128(0), cnt(0), f64(0.0), seen(false) {}
    };

    ColumnDataCollection out_coll(state.exec_ctx.client, output_types);
    ColumnDataAppendState astate;
    out_coll.InitializeAppend(astate);
    DataChunk out_chk;
    out_chk.Initialize(Allocator::DefaultAllocator(), output_types);
    idx_t out_n = 0;
    auto flush_chk = [&]() {
        if (out_n == 0) return;
        out_chk.SetCardinality(out_n);
        out_coll.Append(astate, out_chk);
        out_chk.Reset();
        out_n = 0;
    };

    const size_t F = gfunc_vals.empty() ? 0u : gfunc_vals[0].size();
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> act(gset.begin(), gset.end());
        std::sort(act.begin(), act.end());
        std::unordered_map<std::string, size_t> gmap;
        std::vector<size_t> rep_row;
        std::vector<std::vector<HostAggCell>> accs;
        for (size_t r = 0u; r < nrows; ++r) {
            std::string skey;
            for (size_t k = 0u; k < act.size(); ++k) {
                const Value &kv = fvals[r][finest_group_pos.at(static_cast<size_t>(act[k]))];
                if (kv.IsNull()) {
                    skey.push_back('\x00');
                    continue;
                }
                const std::string sv = kv.ToString();
                const uint32_t sl = static_cast<uint32_t>(sv.size());
                skey.push_back('\x01');
                skey.append(reinterpret_cast<const char *>(&sl), sizeof(sl));
                skey.append(sv);
            }
            std::unordered_map<std::string, size_t>::const_iterator it_g = gmap.find(skey);
            size_t gid = (it_g == gmap.end()) ? rep_row.size() : it_g->second;
            if (it_g == gmap.end()) {
                gmap[skey] = gid;
                rep_row.push_back(r);
                accs.push_back(std::vector<HostAggCell>(A));
            }
            for (size_t a = 0u; a < A; ++a) {
                const TinyHostRollupAggSpec &sp = specs[a];
                HostAggCell &c = accs[gid][a];
                const Value &v0 = fvals[r][k_finest + sp.partial_idx0];
                if (!v0.IsNull()) {
                    if (sp.rollup_op0 == TQEX_GAGG_OP_SUM_I128) {
                        const hugeint_t hv = v0.DefaultCastAs(LogicalType::HUGEINT).GetValue<hugeint_t>();
                        if (!Hugeint::TryAddInPlace(c.i128, hv)) return false;
                    } else if (sp.rollup_op0 == TQEX_GAGG_OP_SUM_F64) {
                        c.f64 += v0.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                    } else if (sp.rollup_op0 == TQEX_GAGG_OP_MIN) {
                        if (!c.seen || v0 < c.mm) c.mm = v0;
                    } else if (sp.rollup_op0 == TQEX_GAGG_OP_MAX) {
                        if (!c.seen || v0 > c.mm) c.mm = v0;
                    }
                    c.seen = true;
                }
                if (sp.has_second_partial) {
                    const Value &v1 = fvals[r][k_finest + sp.partial_idx1];
                    if (!v1.IsNull()) {
                        const hugeint_t hc = v1.DefaultCastAs(LogicalType::HUGEINT).GetValue<hugeint_t>();
                        if (!Hugeint::TryAddInPlace(c.cnt, hc)) return false;
                    }
                }
            }
        }
        for (size_t gid = 0u; gid < rep_row.size(); ++gid) {
            if (out_n == STANDARD_VECTOR_SIZE) flush_chk();
            for (idx_t g = 0; g < total_groups; ++g) {
                out_chk.SetValue(g, out_n,
                                 gset.count(g) ? fvals[rep_row[gid]][finest_group_pos.at(static_cast<size_t>(g))]
                                               : Value(output_types[g]));
            }
            for (size_t a = 0u; a < A; ++a) {
                const TinyHostRollupAggSpec &sp = specs[a];
                const HostAggCell &c = accs[gid][a];
                Value ov(sp.return_type);
                if (sp.orig_op == TQEX_GAGG_OP_COUNT_STAR || sp.orig_op == TQEX_GAGG_OP_COUNT) {
                    ov = Value::HUGEINT(c.seen ? c.i128 : hugeint_t(0)).DefaultCastAs(sp.return_type);
                } else if (sp.orig_op == TQEX_GAGG_OP_AVG && c.cnt > hugeint_t(0)) {
                    double av = ((sp.rollup_op0 == TQEX_GAGG_OP_SUM_I128)
                                     ? Hugeint::Cast<double>(c.i128)
                                     : c.f64) /
                                Hugeint::Cast<double>(c.cnt);
                    if (sp.decimal_post_scale > 0u) {
                        av /= std::pow(10.0, static_cast<double>(sp.decimal_post_scale));
                    }
                    ov = Value::DOUBLE(av).DefaultCastAs(sp.return_type);
                } else if (c.seen && sp.orig_op != TQEX_GAGG_OP_AVG) {
                    if (sp.rollup_op0 == TQEX_GAGG_OP_SUM_I128) {
                        ov = Value::HUGEINT(c.i128).DefaultCastAs(sp.return_type);
                    } else if (sp.rollup_op0 == TQEX_GAGG_OP_SUM_F64) {
                        ov = Value::DOUBLE(c.f64).DefaultCastAs(sp.return_type);
                    } else {
                        ov = c.mm.DefaultCastAs(sp.return_type);
                    }
                }
                out_chk.SetValue(total_groups + a, out_n, ov);
            }
            for (size_t f = 0u; f < F; ++f) {
                out_chk.SetValue(total_groups + A + f, out_n,
                                 Value::BIGINT(gfunc_vals[s][f])
                                     .DefaultCastAs(output_types[total_groups + A + f]));
            }
            ++out_n;
        }
    }
    flush_chk();
    out_table = UploadCollectionToTcrTable(out_coll, output_bindings, state.device_id);
    return true;
}

} // namespace tqex
} // namespace duckdb
