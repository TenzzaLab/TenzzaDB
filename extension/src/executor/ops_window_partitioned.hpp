// SPDX-License-Identifier: Apache-2.0
// Hash-partitioned memory-bounded GPU WINDOW execution (and QUALIFY filter-in-partition)
// for tight VRAM headroom / DS=1 zero-eviction execution.
// Strict -std=c++11.
#pragma once

#include "executor/ops_internal.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "tenzza_sort_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline int &PartitionedWindowDepthRef() {
    static thread_local int depth = 0;
    return depth;
}

struct ScopedPartitionedWindowDepth {
    ScopedPartitionedWindowDepth() { ++PartitionedWindowDepthRef(); }
    ~ScopedPartitionedWindowDepth() { --PartitionedWindowDepthRef(); }
};

inline void CollectWinInputColsLocal(const DeviceTable &input, const Expression &expr,
                                     std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0;
        if (input.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) &&
            ci < used.size()) {
            used[ci] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t ci = expr.Cast<BoundReferenceExpression>().index;
        if (ci < used.size()) used[ci] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        CollectWinInputColsLocal(input, ch, used);
    });
}

inline void CollectBoundWindowAllRefsLocal(const DeviceTable &input,
                                           const BoundWindowExpression &wexpr,
                                           std::vector<uint8_t> &used) {
    for (size_t i = 0u; i < wexpr.partitions.size(); ++i) {
        if (wexpr.partitions[i]) CollectWinInputColsLocal(input, *wexpr.partitions[i], used);
    }
    for (size_t i = 0u; i < wexpr.orders.size(); ++i) {
        if (wexpr.orders[i].expression) {
            CollectWinInputColsLocal(input, *wexpr.orders[i].expression, used);
        }
    }
    for (size_t i = 0u; i < wexpr.arg_orders.size(); ++i) {
        if (wexpr.arg_orders[i].expression) {
            CollectWinInputColsLocal(input, *wexpr.arg_orders[i].expression, used);
        }
    }
    for (size_t i = 0u; i < wexpr.children.size(); ++i) {
        if (wexpr.children[i]) CollectWinInputColsLocal(input, *wexpr.children[i], used);
    }
    if (wexpr.filter_expr) CollectWinInputColsLocal(input, *wexpr.filter_expr, used);
    if (wexpr.offset_expr) CollectWinInputColsLocal(input, *wexpr.offset_expr, used);
    if (wexpr.default_expr) CollectWinInputColsLocal(input, *wexpr.default_expr, used);
    if (wexpr.start_expr) CollectWinInputColsLocal(input, *wexpr.start_expr, used);
    if (wexpr.end_expr) CollectWinInputColsLocal(input, *wexpr.end_expr, used);
}

inline bool ExtractSharedPartitionKeyExprs(const ExecNode &win_node,
                                           const std::vector<uint8_t> *win_needed_or_null,
                                           std::vector<const Expression *> &part_exprs_out) {
    part_exprs_out.clear();
    if (win_node.expressions.empty()) return false;
    bool found_first = false;
    for (size_t w = 0u; w < win_node.expressions.size(); ++w) {
        if (win_needed_or_null != nullptr && w < win_needed_or_null->size() &&
            (*win_needed_or_null)[w] == 0u) {
            continue;
        }
        if (!win_node.expressions[w] ||
            win_node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            return false;
        }
        const BoundWindowExpression &wexpr =
            win_node.expressions[w]->Cast<BoundWindowExpression>();
        if (wexpr.partitions.empty() || wexpr.partitions.size() > 32u) return false;
        for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
            if (!wexpr.partitions[p] || wexpr.partitions[p]->IsVolatile() ||
                wexpr.partitions[p]->HasSubquery() ||
                ExprContainsErrorFunction(*wexpr.partitions[p])) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        }
        if (!found_first) {
            found_first = true;
            part_exprs_out.reserve(wexpr.partitions.size());
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
                part_exprs_out.push_back(wexpr.partitions[p].get());
            }
        } else {
            if (wexpr.partitions.size() != part_exprs_out.size()) return false;
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
                if (!wexpr.partitions[p]->Equals(*part_exprs_out[p])) return false;
            }
        }
    }
    return found_first && !part_exprs_out.empty();
}

// Computes deterministic partition IDs in `[0 .. num_parts - 1]` as a compact `UTINYINT` column
// (`1 B/row`) in bounded 2M-row chunks so hashing wide VARCHAR partition keys never causes OOM.
inline bool ComputeChunkedPartitionIdsU8OnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                              const std::vector<const Expression *> &key_exprs,
                                              uint32_t num_parts, DeviceColumn &part_u8_out) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!sapi.library_loaded || sapi.string_concat == nullptr || !papi.library_loaded ||
        papi.elementwise_where == nullptr) {
        return false;
    }
    if (key_exprs.empty() || key_exprs.size() > 32u || num_parts < 2u || num_parts > 255u) {
        return false;
    }
    const uint64_t n = input.row_count;
    if (n == 0ULL || n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<uint8_t> key_used(input.columns.size(), 0u);
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        CollectWinInputColsLocal(input, *key_exprs[k], key_used);
    }

    DeviceColumn out_u8 = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, n, 0ULL,
                                               false, state.device_id);
    out_u8.has_nulls = false;

    const uint64_t chunk_cap = 2097152ULL; // 2M rows -> <= 16 MiB U64 hash scratch
    uint64_t pos = 0ULL;
    while (pos < n) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t want = std::min<uint64_t>(chunk_cap, n - pos);
        DeviceTable slice;
        if (pos == 0ULL && want == n) {
            slice.row_count = n;
            slice.device_id = state.device_id;
            slice.bindings = input.bindings;
            slice.columns.reserve(input.columns.size());
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (key_used[c] != 0u) {
                    slice.columns.push_back(ShareColumn(input.columns[c]));
                } else {
                    slice.columns.push_back(AllocateDeviceColumn(
                        input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false,
                        state.device_id));
                }
            }
        } else {
            DeviceBuffer d_ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), want, state.device_id);
            slice.row_count = want;
            slice.device_id = state.device_id;
            slice.bindings = input.bindings;
            slice.columns.reserve(input.columns.size());
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (key_used[c] != 0u) {
                    DeviceColumn gc = GatherColumn(input.columns[c], d_ar.As<int32_t>(), want,
                                                   false, state.device_id);
                    if (gc.IsIndexedStoreRef()) EnsureFlatOnGpu(gc, state.device_id);
                    slice.columns.push_back(std::move(gc));
                } else {
                    slice.columns.push_back(AllocateDeviceColumn(
                        input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false,
                        state.device_id));
                }
            }
        }

        std::vector<DeviceColumn> eval_keys;
        eval_keys.reserve(key_exprs.size());
        std::vector<DeviceColumn> flat_holders;
        flat_holders.reserve(key_exprs.size());
        std::vector<TenzzaColumnView> views;
        views.reserve(key_exprs.size());
        char tags[32];
        for (size_t k = 0u; k < key_exprs.size(); ++k) {
            eval_keys.push_back(
                EvaluateExprOnGpu(state, slice, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
            const DeviceColumn *c = &eval_keys.back();
            const LogicalTypeId lid = c->logical_type.id();
            uint8_t tag = 0u;
            if (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) {
                tag = 1u;
            } else if (lid == LogicalTypeId::UHUGEINT) {
                tag = 2u;
            } else if (lid == LogicalTypeId::INTERVAL) {
                tag = 3u;
            } else if (lid == LogicalTypeId::DECIMAL) {
                const uint8_t w = DecimalType::GetWidth(c->logical_type);
                tag = (w <= 4u) ? 5u : ((w <= 9u) ? 6u : 0u);
            }
            tags[k] = static_cast<char>(tag);
            if (c->IsStoreRef() || c->IsTransientDict()) {
                flat_holders.push_back(MaterializeStoreRefToFlatOnGpu(*c, state.device_id));
                c = &flat_holders.back();
            }
            views.push_back(c->MakeView());
        }
        TenzzaColumnView raw_out;
        std::memset(&raw_out, 0, sizeof(raw_out));
        const int32_t rc = sapi.string_concat(
            views.data(), static_cast<uint32_t>(views.size()),
            static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), tags,
            static_cast<uint32_t>(key_exprs.size()), 0u, &raw_out, state.device_id);
        if (rc != TENZZA_STRING_OK || raw_out.d_data == nullptr) return false;

        DeviceColumn hcol;
        hcol.logical_type = LogicalType::UBIGINT;
        hcol.dtype = TENZZA_DTYPE_U64;
        hcol.row_count = raw_out.row_count;
        hcol.device_id = state.device_id;
        hcol.storage_kind = TENZZA_STORAGE_FLAT;
        hcol.has_nulls = false;
        hcol.data = DeviceBuffer::Adopt(raw_out.d_data, raw_out.row_count * sizeof(uint64_t),
                                        state.device_id);
        if (raw_out.d_offs) (void)papi.device_free(raw_out.d_offs, state.device_id);
        if (raw_out.d_lens) (void)papi.device_free(raw_out.d_lens, state.device_id);
        if (raw_out.d_valid_bits) (void)papi.device_free(raw_out.d_valid_bits, state.device_id);

        TenzzaExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 4u;
        prog.output_reg = 3u;
        prog.output_dtype = TENZZA_DTYPE_U8;
        prog.num_inputs = 1u;
        prog.max_live_regs = 4u;
        prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
        prog.instructions[0].dst_reg = 0u;
        prog.instructions[0].src0_reg = 0u;
        prog.instructions[0].result_type = TENZZA_DTYPE_U64;
        prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
        prog.instructions[1].dst_reg = 1u;
        prog.instructions[1].result_type = TENZZA_DTYPE_U64;
        prog.instructions[1].imm_i64 = static_cast<int64_t>(num_parts);
        prog.instructions[2].opcode = TENZZA_EOP_MOD;
        prog.instructions[2].dst_reg = 2u;
        prog.instructions[2].src0_reg = 0u;
        prog.instructions[2].src1_reg = 1u;
        prog.instructions[2].result_type = TENZZA_DTYPE_U64;
        prog.instructions[3].opcode = TENZZA_EOP_CAST;
        prog.instructions[3].dst_reg = 3u;
        prog.instructions[3].src0_reg = 2u;
        prog.instructions[3].result_type = TENZZA_DTYPE_U8;
        std::vector<const DeviceColumn *> ins(1u, &hcol);
        DeviceColumn pid_c = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::UTINYINT);
        hcol = DeviceColumn();

        CheckPrimStatus(
            DeviceMemcpyD2D(papi, out_u8.data.As<uint8_t>() + pos, pid_c.data.Data(), want,
                            state.device_id),
            "ComputeChunkedPartitionIdsU8OnGpu:memcpy_d2d");
        pos += want;
    }

    part_u8_out = std::move(out_u8);
    return true;
}

inline DeviceColumn EvalPartEqU8OnGpu(ExecRuntimeState &state, const DeviceColumn &part_u8,
                                      uint32_t part_id) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_U8;
    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_U8;
    prog.instructions[1].imm_i64 = static_cast<int64_t>(part_id);
    prog.instructions[2].opcode = TENZZA_EOP_EQUAL;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_BOOL;
    std::vector<const DeviceColumn *> ins(1u, &part_u8);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
}

// Hash-partitioned memory-bounded execution for standalone `WINDOW` when full-table window sort
// scratch exceeds live VRAM headroom. Partitions by `hash(partition_keys) % P` (`P = 4..8`),
// evaluates ONLY window columns on each `1/P` slice, restores exact input row order via inverse
// permutation of `all_rids`, and zero-copy shares all pass-through input columns.
template <typename ExecWinSliceFn>
inline bool TryExecutePartitionedWindowOnPreparedInput(
    ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
    const std::vector<uint8_t> *win_needed_or_null, bool share_input_cols,
    ExecWinSliceFn exec_slice_fn, DeviceTable &out_table) {
    if (PartitionedWindowDepthRef() > 0 || input.row_count < 4096ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    std::vector<const Expression *> part_exprs;
    if (!ExtractSharedPartitionKeyExprs(node, win_needed_or_null, part_exprs)) return false;

    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch = input.row_count * 48ULL;
    if (headroom == std::numeric_limits<uint64_t>::max() || est_scratch <= headroom) {
        return false;
    }

    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, (headroom * 2ULL) / 5ULL);
    uint32_t num_parts =
        static_cast<uint32_t>((est_scratch + safe_slice - 1ULL) / safe_slice);
    if (num_parts < 4u) num_parts = 4u;
    if (num_parts > 8u) num_parts = 8u;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.select_nonzero == nullptr) return false;

    DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsU8OnGpu(state, input, part_exprs, num_parts, part_u8)) {
        return false;
    }

    std::vector<uint8_t> win_used(input.columns.size(), 0u);
    for (size_t w = 0u; w < node.expressions.size(); ++w) {
        if (win_needed_or_null != nullptr && w < win_needed_or_null->size() &&
            (*win_needed_or_null)[w] == 0u) {
            continue;
        }
        CollectBoundWindowAllRefsLocal(
            input, node.expressions[w]->Cast<BoundWindowExpression>(), win_used);
    }

    ScopedPartitionedWindowDepth depth_guard;
    const size_t n_win = node.expressions.size();
    std::vector<DeviceTable> rid_tables;
    std::vector<std::vector<DeviceTable>> win_col_tables(n_win);
    rid_tables.reserve(num_parts);
    for (size_t w = 0u; w < n_win; ++w) win_col_tables[w].reserve(num_parts);

    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, p);
        DeviceBuffer d_rids(input.row_count * sizeof(uint32_t), state.device_id);
        uint64_t part_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(pmask.data.As<uint8_t>(), nullptr, input.row_count,
                                            d_rids.As<uint32_t>(), &part_n, state.device_id),
                        "TryExecutePartitionedWindow:select_nonzero");
        pmask = DeviceColumn();
        state.RecordKernelLaunch(1ULL);
        if (part_n == 0ULL) continue;

        DeviceTable part_in;
        part_in.row_count = part_n;
        part_in.device_id = state.device_id;
        part_in.bindings = input.bindings;
        part_in.columns.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            if (win_used[c] != 0u) {
                part_in.columns.push_back(
                    GatherColumn(input.columns[c], d_rids.As<int32_t>(), part_n, false,
                                 state.device_id));
            } else {
                part_in.columns.push_back(AllocateDeviceColumn(
                    input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false,
                    state.device_id));
            }
        }

        DeviceTable part_win = exec_slice_fn(part_in);
        part_in = DeviceTable();

        // Compact d_rids to exact `part_n` allocation before storing across partitions.
        DeviceColumn rid_col;
        rid_col.logical_type = LogicalType::UINTEGER;
        rid_col.dtype = TENZZA_DTYPE_U32;
        rid_col.row_count = part_n;
        rid_col.device_id = state.device_id;
        rid_col.has_nulls = false;
        rid_col.data.Allocate(part_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(DeviceMemcpyD2D(papi, rid_col.data.Data(), d_rids.Data(),
                                        part_n * sizeof(uint32_t), state.device_id),
                        "TryExecutePartitionedWindow:copy_rids");
        d_rids.Reset();

        DeviceTable rid_t;
        rid_t.row_count = part_n;
        rid_t.device_id = state.device_id;
        rid_t.bindings.push_back(ColumnBinding(0, 0));
        rid_t.columns.push_back(std::move(rid_col));
        rid_tables.push_back(std::move(rid_t));

        for (size_t w = 0u; w < n_win; ++w) {
            if (win_needed_or_null != nullptr && w < win_needed_or_null->size() &&
                (*win_needed_or_null)[w] == 0u) {
                continue;
            }
            DeviceTable wt;
            wt.row_count = part_n;
            wt.device_id = state.device_id;
            wt.bindings.push_back(ColumnBinding(0, 0));
            wt.columns.push_back(std::move(part_win.columns[w]));
            win_col_tables[w].push_back(std::move(wt));
        }
    }
    part_u8 = DeviceColumn();

    // Sort concatenated `all_rids` (U32) ascending to obtain inverse permutation `d_inv_perm`.
    vector<LogicalType> rid_types(1u, LogicalType::UINTEGER);
    vector<ColumnBinding> rid_binds(1u, ColumnBinding(0, 0));
    DeviceTable all_rids_tbl =
        ConcatDeviceTablesOnGpu(state, rid_tables, rid_types, rid_binds);
    rid_tables.clear();

    TenzzaColumnView rview = all_rids_tbl.columns[0].MakeView();
    TenzzaTableDesc rtdesc;
    std::memset(&rtdesc, 0, sizeof(rtdesc));
    rtdesc.num_cols = 1u;
    rtdesc.row_count = all_rids_tbl.row_count;
    rtdesc.cols = &rview;
    TenzzaSortKeySpec rspec;
    std::memset(&rspec, 0, sizeof(rspec));
    rspec.col_idx = 0u;
    rspec.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
    TenzzaSortPlanDesc rplan;
    std::memset(&rplan, 0, sizeof(rplan));
    rplan.num_keys = 1u;
    rplan.keys = &rspec;

    DeviceBuffer d_inv_perm(all_rids_tbl.row_count * sizeof(uint32_t), state.device_id);
    uint64_t sorted_n = 0ULL;
    DispatchSortMultiKey(rtdesc, rplan, d_inv_perm.As<uint32_t>(), &sorted_n, state.device_id);
    state.RecordKernelLaunch(1ULL);
    all_rids_tbl = DeviceTable();

    DeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    if (share_input_cols) {
        out.bindings = node.output_bindings;
        out.columns.reserve(input.columns.size() + n_win);
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            out.columns.push_back(ShareColumn(input.columns[c]));
        }
    } else {
        out.columns.reserve(n_win);
    }

    for (size_t w = 0u; w < n_win; ++w) {
        if (win_needed_or_null != nullptr && w < win_needed_or_null->size() &&
            (*win_needed_or_null)[w] == 0u) {
            out.columns.push_back(DeviceColumn());
            continue;
        }
        const LogicalType &wt = win_col_tables[w][0].columns[0].logical_type;
        vector<LogicalType> wtypes(1u, wt);
        vector<ColumnBinding> wbinds(1u, ColumnBinding(0, 0));
        DeviceTable cat_w =
            ConcatDeviceTablesOnGpu(state, win_col_tables[w], wtypes, wbinds);
        win_col_tables[w].clear();
        out.columns.push_back(
            GatherColumn(cat_w.columns[0], d_inv_perm.As<int32_t>(), sorted_n, false,
                         state.device_id));
    }

    out_table = std::move(out);
    return true;
}

// Hash-partitioned QUALIFY `FILTER -> [0..4 PROJECTION] -> WINDOW` execution (used under DS=1 or
// tight headroom): applies the QUALIFY filter INSIDE each `1/P` partition slice before combining
// survivors, keeping peak VRAM < 1 GiB with zero evictions.
template <typename ExecWinSliceFn>
inline bool TryExecutePartitionedQualifyFilter(ExecRuntimeState &state,
                                               const ExecNode &filter_node,
                                               const std::vector<const ExecNode *> &peeled_projs,
                                               const ExecNode &win_node,
                                               ExecWinSliceFn exec_slice_fn,
                                               DeviceTable &out_table) {
    if (PartitionedWindowDepthRef() > 0 || filter_node.expressions.empty()) return false;
    if (win_node.children.size() != 1u || !win_node.children[0] || win_node.expressions.empty()) {
        return false;
    }
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi] || ExprContainsErrorFunction(*filter_node.expressions[fi])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*filter_node.expressions[fi]);
    }
    std::vector<const Expression *> part_exprs;
    if (!ExtractSharedPartitionKeyExprs(win_node, nullptr, part_exprs)) return false;

    const uint64_t pre_headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (pre_headroom == std::numeric_limits<uint64_t>::max()) return false;

    DeviceTable base_in = ExecuteExecNode(state, *win_node.children[0]);
    EnsureHostTableUploadedToGpu(state, base_in);
    EnsureCompactedOnGpu(base_in, state.device_id);
    if (base_in.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings,
                                             state.device_id);
        return true;
    }
    if (base_in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_scratch = base_in.row_count * 48ULL;
    const bool use_part = (base_in.row_count >= 4096ULL && est_scratch > headroom);

    const uint32_t num_parts =
        use_part
            ? std::max<uint32_t>(
                  4u, std::min<uint32_t>(
                          8u, static_cast<uint32_t>(
                                  (est_scratch + std::max<uint64_t>(64ULL << 20, (headroom * 2ULL) / 5ULL) - 1ULL) /
                                  std::max<uint64_t>(64ULL << 20, (headroom * 2ULL) / 5ULL))))
            : 1u;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.select_nonzero == nullptr) return false;

    DeviceColumn part_u8;
    if (num_parts > 1u &&
        !ComputeChunkedPartitionIdsU8OnGpu(state, base_in, part_exprs, num_parts, part_u8)) {
        return false;
    }

    ScopedPartitionedWindowDepth depth_guard;
    std::vector<DeviceTable> surv_parts;
    surv_parts.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable slice_in;
        if (num_parts == 1u) {
            slice_in = std::move(base_in);
        } else {
            DeviceColumn pmask = EvalPartEqU8OnGpu(state, part_u8, p);
            DeviceBuffer d_rids(base_in.row_count * sizeof(uint32_t), state.device_id);
            uint64_t part_n = 0ULL;
            CheckPrimStatus(papi.select_nonzero(pmask.data.As<uint8_t>(), nullptr,
                                                base_in.row_count, d_rids.As<uint32_t>(), &part_n,
                                                state.device_id),
                            "TryExecutePartitionedQualifyFilter:part_select");
            pmask = DeviceColumn();
            state.RecordKernelLaunch(1ULL);
            if (part_n == 0ULL) continue;
            slice_in = GatherTable(base_in, d_rids.As<int32_t>(), part_n, false, state.device_id);
        }

        DeviceTable stage = exec_slice_fn(slice_in);
        slice_in = DeviceTable();
        for (size_t pi = peeled_projs.size(); pi > 0u; --pi) {
            stage = ExecuteProjectionNodeWithInput(state, *peeled_projs[pi - 1u], std::move(stage));
        }

        DeviceColumn pred = EvaluateConjunctionOnGpu(state, stage, filter_node.expressions,
                                                     ExprLoweringSite::WHERE_FILTER);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
        DeviceBuffer d_keep(stage.row_count * sizeof(uint32_t), state.device_id);
        uint64_t keep_n = 0ULL;
        CheckPrimStatus(
            papi.select_nonzero(pred.data.As<uint8_t>(),
                                pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                stage.row_count, d_keep.As<uint32_t>(), &keep_n, state.device_id),
            "TryExecutePartitionedQualifyFilter:qualify_select");
        pred = DeviceColumn();
        state.RecordKernelLaunch(1ULL);
        if (keep_n == 0ULL) continue;

        DeviceTable kept;
        kept.row_count = keep_n;
        kept.device_id = state.device_id;
        kept.bindings = filter_node.output_bindings;
        if (filter_node.projection_map.empty()) {
            kept.columns.reserve(stage.columns.size());
            for (size_t c = 0u; c < stage.columns.size(); ++c) {
                kept.columns.push_back(
                    GatherColumn(stage.columns[c], d_keep.As<int32_t>(), keep_n, false,
                                 state.device_id));
            }
        } else {
            kept.columns.reserve(filter_node.projection_map.size());
            for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                kept.columns.push_back(GatherColumn(stage.columns[filter_node.projection_map[i]],
                                                    d_keep.As<int32_t>(), keep_n, false,
                                                    state.device_id));
            }
        }
        surv_parts.push_back(std::move(kept));
    }

    if (surv_parts.empty()) {
        out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings,
                                             state.device_id);
        return true;
    }
    if (surv_parts.size() == 1u) {
        out_table = std::move(surv_parts[0]);
        return true;
    }
    out_table = ConcatDeviceTablesOnGpu(state, surv_parts, filter_node.output_types,
                                        filter_node.output_bindings);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
