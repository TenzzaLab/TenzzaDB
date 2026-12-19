// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU execution for extended aggregates and exact composite grouping,
// mixed standard + extended aggregates, universal per-aggregate FILTER (WHERE ...),
// GROUPING SETS / ROLLUP / CUBE + GROUPING(...) bitmask materialization, and
// reusable multi-table GPU concatenation.
// Strict -std=c++11.

#include "runtime/tcr_fragment_ops_agg_ext.hpp"

#include "planner/fragment_pushdown.hpp"
#include "planner/tcr_type.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_composite_keys.hpp"
#include "runtime/tcr_primitives_api.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tqex {

// Defined in tcr_fragment_executor.cpp: host-backed tiny-table bridge.
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);

namespace {

inline void SetExtExprInstr(TqexExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0,
                            uint8_t s1, uint8_t s2, uint8_t dtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = dtype;
    ins.imm_i64 = imm_i64;
}

TcrDeviceTable MakeEmptySchemaTable(const vector<LogicalType> &types,
                                    const vector<ColumnBinding> &bindings, int32_t device_id) {
    TcrDeviceTable empty;
    empty.row_count = 0ULL;
    empty.device_id = device_id;
    empty.bindings = bindings;
    empty.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TQEX_TCR_I64;
        }
        empty.columns.push_back(
            AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return empty;
}

void ShareInputFilterBitmask(const TcrDeviceTable &src, TcrDeviceTable &dst) {
    dst.has_filter_bitmask = src.has_filter_bitmask;
    if (src.has_filter_bitmask) {
        dst.filter_bitmask = src.filter_bitmask.Share();
    } else {
        dst.filter_bitmask.Reset();
    }
    dst.has_filter_surviving_count = src.has_filter_surviving_count;
    dst.filter_surviving_count = src.filter_surviving_count;
    if (!src.filter_surviving_row_ids.Empty()) {
        dst.filter_surviving_row_ids = src.filter_surviving_row_ids.Share();
    } else {
        dst.filter_surviving_row_ids.Reset();
    }
}

void RecordExecutedAggVariant(TcrExecRuntimeState &state, int32_t executed_variant,
                              bool is_ungrouped) {
    if (is_ungrouped) {
        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
        return;
    }
    switch (static_cast<TqexGroupAggVariant>(executed_variant)) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:
        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
        break;
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:
        state.RecordVariant("agg.a1_smem_direct", "grouped_fixed_count_topn");
        break;
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:
        state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        break;
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG:
        state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
        break;
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED:
        state.RecordVariant("agg.a5_radix_partitioned", "grouped_pair_heavy_agg");
        break;
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:
        state.RecordVariant("agg.a6_sort_radix257", "grouped_agg_sort_radix257");
        break;
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:
        state.RecordVariant("agg.a7_bloom_topk", "grouped_agg_bloom_topk");
        break;
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:
        state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
        break;
    case TQEX_GAGG_VARIANT_A4_GLOBAL_HASH:
    default:
        state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
        break;
    }
}

// Pairwise GPU concatenation of two non-empty flat/ref TcrDeviceTables with identical schema.
TcrDeviceTable ConcatTwoTablesOnGpu(TcrExecRuntimeState &state, TcrDeviceTable &lhs,
                                    TcrDeviceTable &rhs, const vector<LogicalType> &output_types,
                                    const vector<ColumnBinding> &output_bindings) {
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);

    if (lhs.row_count == 0ULL) {
        rhs.bindings = output_bindings;
        return std::move(rhs);
    }
    if (rhs.row_count == 0ULL) {
        lhs.bindings = output_bindings;
        return std::move(lhs);
    }

    const size_t ncols = output_types.size();
    if (lhs.columns.size() != ncols || rhs.columns.size() != ncols) {
        throw InternalException("ConcatTwoTablesOnGpu column count mismatch");
    }

    const uint64_t n_lhs = lhs.row_count;
    const uint64_t n_rhs = rhs.row_count;
    if (n_lhs > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - n_rhs) {
        throw OutOfRangeException("ConcatTwoTablesOnGpu row count exceeds 32-bit gather limit");
    }
    const uint64_t out_n = n_lhs + n_rhs;

    EnsureTableFlatOnGpu(lhs, state.device_id);
    EnsureTableFlatOnGpu(rhs, state.device_id);

    for (size_t c = 0u; c < ncols; ++c) {
        if (lhs.columns[c].logical_type != output_types[c]) {
            lhs.columns[c] = CastColumnOnGpu(state, lhs.columns[c], output_types[c]);
        }
        if (rhs.columns[c].logical_type != output_types[c]) {
            rhs.columns[c] = CastColumnOnGpu(state, rhs.columns[c], output_types[c]);
        }
    }

    // arange = [0, 1, ..., out_n - 1]
    TcrDeviceColumn arange_col;
    arange_col.logical_type = LogicalType::INTEGER;
    arange_col.dtype = TQEX_TCR_I32;
    arange_col.row_count = out_n;
    arange_col.has_nulls = false;
    arange_col.device_id = state.device_id;
    arange_col.data = MakeArangeI32OnGpu(0LL, out_n, state.device_id);

    // is_lhs = (arange < n_lhs)
    TqexExprProgramDesc is_lhs_prog;
    std::memset(&is_lhs_prog, 0, sizeof(is_lhs_prog));
    is_lhs_prog.num_instructions = 3u;
    is_lhs_prog.output_reg = 2u;
    is_lhs_prog.output_dtype = TQEX_TCR_BOOL;
    is_lhs_prog.num_inputs = 1u;
    is_lhs_prog.max_live_regs = 3u;
    SetExtExprInstr(is_lhs_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_I32);
    SetExtExprInstr(is_lhs_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0, TQEX_TCR_I32,
                    static_cast<int64_t>(n_lhs));
    SetExtExprInstr(is_lhs_prog.instructions[2], TQEX_EOP_LESS_THAN, 2, 0, 1, 0, TQEX_TCR_BOOL);
    std::vector<const TcrDeviceColumn *> arange_in(1u, &arange_col);
    TcrDeviceColumn is_lhs_col =
        RunCompiledProgramOnGpu(state, is_lhs_prog, arange_in, LogicalType::BOOLEAN);

    // lhs_idx = CASE WHEN is_lhs THEN arange ELSE -1 END
    TqexExprProgramDesc lhs_idx_prog;
    std::memset(&lhs_idx_prog, 0, sizeof(lhs_idx_prog));
    lhs_idx_prog.num_instructions = 4u;
    lhs_idx_prog.output_reg = 3u;
    lhs_idx_prog.output_dtype = TQEX_TCR_I32;
    lhs_idx_prog.num_inputs = 2u;
    lhs_idx_prog.max_live_regs = 4u;
    SetExtExprInstr(lhs_idx_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
    SetExtExprInstr(lhs_idx_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
    SetExtExprInstr(lhs_idx_prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_I32,
                    -1LL);
    SetExtExprInstr(lhs_idx_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2, TQEX_TCR_I32);

    // rhs_idx = CASE WHEN is_lhs THEN -1 ELSE (arange - n_lhs) END
    TqexExprProgramDesc rhs_idx_prog;
    std::memset(&rhs_idx_prog, 0, sizeof(rhs_idx_prog));
    rhs_idx_prog.num_instructions = 6u;
    rhs_idx_prog.output_reg = 5u;
    rhs_idx_prog.output_dtype = TQEX_TCR_I32;
    rhs_idx_prog.num_inputs = 2u;
    rhs_idx_prog.max_live_regs = 6u;
    SetExtExprInstr(rhs_idx_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
    SetExtExprInstr(rhs_idx_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
    SetExtExprInstr(rhs_idx_prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_I32,
                    static_cast<int64_t>(n_lhs));
    SetExtExprInstr(rhs_idx_prog.instructions[3], TQEX_EOP_SUBTRACT, 3, 1, 2, 0, TQEX_TCR_I32);
    SetExtExprInstr(rhs_idx_prog.instructions[4], TQEX_EOP_CONSTANT, 4, 0, 0, 0, TQEX_TCR_I32,
                    -1LL);
    SetExtExprInstr(rhs_idx_prog.instructions[5], TQEX_EOP_CASE_WHEN, 5, 0, 4, 3, TQEX_TCR_I32);

    std::vector<const TcrDeviceColumn *> idx_in;
    idx_in.push_back(&is_lhs_col);
    idx_in.push_back(&arange_col);
    TcrDeviceColumn lhs_idx_col =
        RunCompiledProgramOnGpu(state, lhs_idx_prog, idx_in, LogicalType::INTEGER);
    TcrDeviceColumn rhs_idx_col =
        RunCompiledProgramOnGpu(state, rhs_idx_prog, idx_in, LogicalType::INTEGER);

    TcrDeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = output_bindings;
    out.columns.reserve(ncols);

    for (size_t c = 0u; c < ncols; ++c) {
        TcrDeviceColumn lg = GatherTcrColumn(lhs.columns[c], lhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);
        TcrDeviceColumn rg = GatherTcrColumn(rhs.columns[c], rhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);

        TqexExprProgramDesc mux_prog;
        std::memset(&mux_prog, 0, sizeof(mux_prog));
        mux_prog.num_instructions = 4u;
        mux_prog.output_reg = 3u;
        mux_prog.output_dtype = static_cast<uint8_t>(lg.dtype);
        mux_prog.num_inputs = 3u;
        mux_prog.max_live_regs = 4u;
        if (lg.dtype == TQEX_TCR_I128) {
            mux_prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
        }
        if (lg.dtype == TQEX_TCR_VARCHAR) {
            mux_prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        }
        SetExtExprInstr(mux_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
        SetExtExprInstr(mux_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
                        static_cast<uint8_t>(lg.dtype));
        SetExtExprInstr(mux_prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
                        static_cast<uint8_t>(rg.dtype));
        SetExtExprInstr(mux_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2,
                        static_cast<uint8_t>(lg.dtype));

        std::vector<const TcrDeviceColumn *> mux_in;
        mux_in.push_back(&is_lhs_col);
        mux_in.push_back(&lg);
        mux_in.push_back(&rg);
        out.columns.push_back(
            RunCompiledProgramOnGpu(state, mux_prog, mux_in, output_types[c]));
    }
    return out;
}

// Truncates an F64 GPU column toward zero and casts to the underlying signed integer storage
// of a narrow DECIMAL(width <= 18, scale), matching DuckDB 1.3.0 CastInterpolation semantics.
TcrDeviceColumn TruncF64ToNarrowDecimalOnGpu(TcrExecRuntimeState &state,
                                             const TcrDeviceColumn &src_f64,
                                             const LogicalType &decimal_type) {
    TqexTcrDType target_dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(decimal_type, target_dt)) {
        throw NotImplementedException("Unsupported DECIMAL quantile_cont type: " +
                                      decimal_type.ToString());
    }
    if (src_f64.row_count == 0ULL) {
        return AllocateDeviceColumn(decimal_type, target_dt, 0ULL, 0ULL, true, state.device_id);
    }
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = static_cast<uint8_t>(target_dt);
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    SetExtExprInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_F64);
    SetExtExprInstr(prog.instructions[1], TQEX_EOP_TRUNC, 1, 0, 0, 0, TQEX_TCR_F64);
    SetExtExprInstr(prog.instructions[2], TQEX_EOP_CAST, 2, 1, 0, 0,
                    static_cast<uint8_t>(target_dt));
    std::vector<const TcrDeviceColumn *> ins(1u, &src_f64);
    TcrDeviceColumn out = RunCompiledProgramOnGpu(state, prog, ins, decimal_type);
    out.logical_type = decimal_type;
    return out;
}

struct PreparedExtAggItem {
    TqexGroupAggOpKind agg_op;
    bool is_extended_op;
    bool has_value_col;
    bool has_order_col;
    uint32_t value_col_idx;
    bool has_filter_mask;
    TcrDeviceBuffer filter_bitmask;
    TqexGroupAggExtSpec ext_spec;
    LogicalType return_type;
    LogicalType kernel_out_type;
    TqexTcrDType kernel_out_dtype;
    uint64_t varchar_out_cap;
    uint8_t decimal_post_scale;
    bool decimal_cont_quantile_trunc;

    PreparedExtAggItem()
        : agg_op(TQEX_GAGG_OP_COUNT_STAR),
          is_extended_op(false),
          has_value_col(false),
          has_order_col(false),
          value_col_idx(0u),
          has_filter_mask(false),
          return_type(LogicalType::BIGINT),
          kernel_out_type(LogicalType::BIGINT),
          kernel_out_dtype(TQEX_TCR_I64),
          varchar_out_cap(0ULL),
          decimal_post_scale(0u),
          decimal_cont_quantile_trunc(false) {
        std::memset(&ext_spec, 0, sizeof(ext_spec));
        ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
        ext_spec.quantile_q = 0.5;
    }
};

// A projection can put one Boolean column into several different slots.
// Reuse packed bits only for identical deterministic expressions or identical
// live input buffers, including their validity and source table identity.
const TcrDeviceColumn *DirectFilterInput(const TcrDeviceTable &input, const Expression &expr) {
    idx_t index = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        index = expr.Cast<BoundReferenceExpression>().index;
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth || !input.FindColumnByBinding(ref.binding, index)) return nullptr;
    } else return nullptr;
    if (index >= input.columns.size() || input.columns[index].dtype != TQEX_TCR_BOOL) return nullptr;
    return &input.columns[index];
}

bool SameFilterInput(const TcrDeviceColumn *a, const TcrDeviceColumn *b) {
    if (!a || !b || a->row_count != b->row_count || a->device_id != b->device_id ||
        a->storage_kind != b->storage_kind || a->has_nulls != b->has_nulls) return false;
    if (a->IsStoreRef()) {
        return a->ref_table_hash == b->ref_table_hash && a->ref_col_idx == b->ref_col_idx &&
               a->ref_table_rows == b->ref_table_rows;
    }
    return !a->data.Empty() && a->data.Data() == b->data.Data() &&
           a->valid_bits.Data() == b->valid_bits.Data();
}

struct PackedAggregateFilter {
    const Expression *expr;
    const TcrDeviceColumn *input;
    size_t owner;
};

// Ordinary compound grouping can share exact integer states too. This is
// only a cost decision. The device-side dispatcher checks resolved buffers,
// masks, output types and the actual scratch footprint before any reuse.
bool PreferSharedIntegerGroup(const TcrExecNode &node) {
    if (node.kind != TcrExecNodeKind::AGGREGATE || node.groups.size() < 2u ||
        node.children.size() != 1u || !node.children[0] || node.is_two_stage_gpu_agg ||
        node.expressions.size() < 2u || node.extended_agg_specs.size() != node.expressions.size())
        return false;
    const auto &child = *node.children[0];
    // Avoid creating a dense per-group state when most groups are singletons.
    // The same bound is applied to actual group counts by the native path.
    if (child.has_estimated_cardinality && child.estimated_cardinality) {
        const uint64_t rows = child.estimated_cardinality;
        if (rows <= 256ULL) return false;
        const size_t slots = std::min<size_t>(node.expressions.size(), TQEX_GROUPED_AGG_MAX_AGGS);
        if (node.has_estimated_cardinality && node.estimated_cardinality > 256ULL &&
            node.estimated_cardinality > rows / (slots * 12u)) return false;
    }
    for (const auto &key : node.groups) {
        if (!key || !ResolveTcrType(key->return_type).InlineFixed64() ||
            key->IsVolatile() || key->HasSubquery()) return false;
    }

    bool arithmetic = false, shared = false;
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        const auto op = node.extended_agg_specs[i].agg_op;
        if (op == TQEX_GAGG_OP_COUNT_STAR) continue;
        if (op != TQEX_GAGG_OP_SUM_I128 && op != TQEX_GAGG_OP_COUNT && op != TQEX_GAGG_OP_AVG)
            return false;
        const auto &agg = node.expressions[i]->Cast<BoundAggregateExpression>();
        if (agg.children.size() != 1u || !agg.children[0] || agg.IsDistinct() ||
            agg.children[0]->IsVolatile() || agg.children[0]->HasSubquery() ||
            (agg.filter && agg.filter->IsVolatile())) return false;
        const auto info = ResolveTcrType(agg.children[0]->return_type);
        if (!info.InlineFixed64() || info.dtype == TQEX_TCR_F32 || info.dtype == TQEX_TCR_F64)
            return false;
        arithmetic |= op == TQEX_GAGG_OP_SUM_I128 || op == TQEX_GAGG_OP_AVG;
        // Within a physical batch, equivalent inputs and predicates can use
        // one count or sum. Independent columns still batch their outputs.
        const size_t first = i - i % TQEX_GROUPED_AGG_MAX_AGGS;
        for (size_t j = first; !shared && j < i; ++j) {
            const auto &prior = node.expressions[j]->Cast<BoundAggregateExpression>();
            if (bool(prior.filter) != bool(agg.filter) ||
                (agg.filter && !agg.filter->Equals(*prior.filter))) continue;
            shared = prior.children.empty() || agg.children[0]->Equals(*prior.children[0]);
        }
    }
    return arithmetic && (shared || node.expressions.size() >= 3u);
}

// Executes tqex_grouped_agg_v2_eval_ext_v1 (or _eval_v1 when batch has no extended ops)
// with adaptive grow-and-retry on TQEX_GAGG_ERR_BUFFER_TOO_SMALL (both group cap and VARCHAR cap).
void RunExtendedAggBatchWithRetry(
    TcrExecRuntimeState &state, const TcrDeviceTable &work_table,
    const std::vector<TqexGroupKeySpec> &key_specs,
    const std::vector<TqexGroupAggSpec> &agg_specs,
    const std::vector<TqexGroupAggExtSpec> &ext_specs, bool batch_has_ext,
    const std::vector<LogicalType> &out_agg_types,
    const std::vector<TqexTcrDType> &out_agg_dtypes,
    const std::vector<uint64_t> &out_agg_vcaps, uint64_t ndv_hint, bool materialize_keys,
    std::vector<TcrDeviceColumn> &out_key_cols, std::vector<TcrDeviceColumn> &out_agg_cols,
    TqexGroupAggResultDesc &final_res, TcrDeviceBuffer *representatives_out = nullptr,
    bool shared_standard_a4 = false) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    batch_has_ext = batch_has_ext || shared_standard_a4;
    if (batch_has_ext) {
        if (!api.HasGroupedAggV2Ext()) {
            throw NotImplementedException(
                "Zero-LibTorch tqex_grouped_agg_v2_eval_ext_v1 symbol unavailable in libtqex_rocm_fast.so");
        }
    } else if (!api.HasGroupedAggV2()) {
        throw NotImplementedException(
            "Zero-LibTorch tqex_grouped_agg_v2_eval_v1 symbol unavailable in libtqex_rocm_fast.so");
    }

    std::vector<TqexTcrColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        work_views.push_back(work_table.columns[c].MakeView());
    }
    TqexTcrTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0];

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = shared_standard_a4 ? TQEX_GAGG_VARIANT_A4_GLOBAL_HASH : TQEX_GAGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.aggs = agg_specs.empty() ? nullptr : &agg_specs[0];
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;

    const uint64_t eff_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    const uint64_t max_possible_groups =
        (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_rows);
    // A compound NDV estimate often reflects only one key. Reserve at least
    // one output tile so a small underestimate need not repeat a full scan.
    const uint64_t initial_floor = batch_has_ext && plan.num_keys > 1u ? 256ULL : 64ULL;

    uint64_t cap_groups = 1ULL;
    if (plan.num_keys == 0u) {
        cap_groups = 1ULL;
    } else if (ndv_hint > 0ULL) {
        const uint64_t kMaxInitCap = 4194304ULL;
        cap_groups = std::min<uint64_t>(
            max_possible_groups,
            std::max<uint64_t>(initial_floor, std::min<uint64_t>(ndv_hint + (ndv_hint >> 2u), kMaxInitCap)));
    } else {
        cap_groups = std::min<uint64_t>(
            max_possible_groups,
            std::max<uint64_t>(64ULL, std::min<uint64_t>(eff_rows, 1048576ULL)));
    }

    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const uint64_t kInitVarcharCap = 256ULL << 20;
    uint64_t varchar_out_boost = 1ULL;
    TcrDeviceBuffer d_rep_row_ids;

    for (int attempt = 0; attempt < 24; ++attempt) {
        plan.ndv_hint = (attempt > 0) ? cap_groups
                                      : ((ndv_hint > 0ULL)
                                             ? std::min<uint64_t>(max_possible_groups, ndv_hint)
                                             : 0ULL);
        if (batch_has_ext && plan.num_keys > 1u && plan.ndv_hint && plan.ndv_hint < initial_floor)
            plan.ndv_hint = std::min<uint64_t>(max_possible_groups, initial_floor);
        d_rep_row_ids.Allocate(cap_groups * sizeof(uint32_t), state.device_id);

        auto compute_vcap = [&](const TcrDeviceColumn *src_col, uint64_t explicit_cap) -> uint64_t {
            const bool src_exact =
                (src_col != nullptr && !src_col->IsStoreRef() && src_col->byte_count > 0ULL);
            const uint64_t base_per_group = 128ULL;
            uint64_t est = (cap_groups <= kMaxFlatVarcharCap / base_per_group)
                               ? std::max<uint64_t>(1048576ULL, cap_groups * base_per_group)
                               : kMaxFlatVarcharCap;
            if (varchar_out_boost == 1ULL) {
                if (est > kInitVarcharCap) {
                    est = kInitVarcharCap;
                }
            } else {
                est = (est <= kMaxFlatVarcharCap / varchar_out_boost)
                          ? (est * varchar_out_boost)
                          : kMaxFlatVarcharCap;
            }
            if (src_exact) {
                const uint64_t exact_cap = std::max<uint64_t>(
                    16ULL, (explicit_cap > 0ULL) ? explicit_cap : src_col->byte_count);
                if (varchar_out_boost >= 64ULL || exact_cap <= kInitVarcharCap) {
                    return std::min<uint64_t>(kMaxFlatVarcharCap, exact_cap);
                }
                return std::max<uint64_t>(16ULL, std::min<uint64_t>(exact_cap, est));
            }
            return std::max<uint64_t>(16ULL, std::min<uint64_t>(kMaxFlatVarcharCap, est));
        };

        bool any_out_varchar = false;
        uint64_t max_vcap = 0ULL;

        out_key_cols.clear();
        std::vector<TqexTcrColumnView> out_key_views;
        if (materialize_keys && plan.num_keys > 0u) {
            out_key_cols.reserve(plan.num_keys);
            out_key_views.reserve(plan.num_keys);
            for (uint32_t k = 0u; k < plan.num_keys; ++k) {
                const TcrDeviceColumn &src_k = work_table.columns[key_specs[k].col_idx];
                uint64_t vcap = 0ULL;
                if (src_k.dtype == TQEX_TCR_VARCHAR) {
                    any_out_varchar = true;
                    vcap = compute_vcap(&src_k, 0ULL);
                    if (vcap > max_vcap) {
                        max_vcap = vcap;
                    }
                }
                out_key_cols.push_back(AllocateDeviceColumn(src_k.logical_type, src_k.dtype,
                                                            cap_groups, vcap, true,
                                                            state.device_id));
                out_key_views.push_back(out_key_cols.back().MakeMutableView());
            }
        }

        out_agg_cols.clear();
        std::vector<TqexTcrColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs);
        out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            uint64_t avcap = 0ULL;
            if (out_agg_dtypes[a] == TQEX_TCR_VARCHAR) {
                any_out_varchar = true;
                const TcrDeviceColumn *src_a =
                    (agg_specs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR &&
                     agg_specs[a].value_col_idx < work_table.columns.size())
                        ? &work_table.columns[agg_specs[a].value_col_idx]
                        : nullptr;
                avcap = compute_vcap(src_a, out_agg_vcaps[a]);
                if (avcap > max_vcap) {
                    max_vcap = avcap;
                }
            }
            out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a],
                                                        cap_groups, avcap, true, state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }

        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = d_rep_row_ids.As<uint32_t>();
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0];

        const int32_t rc =
            batch_has_ext
                ? api.grouped_agg_v2_eval_ext(&work_desc, &plan,
                                              ext_specs.empty() ? nullptr : &ext_specs[0],
                                              &final_res, state.device_id)
                : api.grouped_agg_v2_eval(&work_desc, &plan, &final_res, state.device_id);

        if (rc == TQEX_GAGG_ERR_BUFFER_TOO_SMALL) {
            const bool varchar_shortage =
                any_out_varchar && final_res.out_num_groups > 0ULL &&
                final_res.out_num_groups <= cap_groups;
            if (varchar_shortage) {
                if (max_vcap < kMaxFlatVarcharCap && varchar_out_boost < 4096ULL) {
                    varchar_out_boost *= 4ULL;
                    continue;
                }
                ThrowOnGroupedAggV2Status(rc);
            }
            if (final_res.out_num_groups > cap_groups) {
                cap_groups = final_res.out_num_groups;
            } else {
                const uint64_t next_cap =
                    std::min<uint64_t>(max_possible_groups, std::max<uint64_t>(cap_groups * 2ULL, 64ULL));
                if (next_cap <= cap_groups) {
                    ThrowOnGroupedAggV2Status(rc);
                }
                cap_groups = next_cap;
            }
            continue;
        }

        ThrowOnGroupedAggV2Status(rc);

        const uint64_t out_groups = final_res.out_num_groups;
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            out_key_cols[k].row_count = out_groups;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
        }
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_groups;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
        }

        RecordExecutedAggVariant(state, final_res.executed_variant, plan.num_keys == 0u);
        state.RecordKernelLaunch(1ULL);
        if (representatives_out) *representatives_out = std::move(d_rep_row_ids);
        return;
    }

    throw InternalException("Extended GPU grouped aggregation exceeded buffer-growth retry limit");
}

// Evaluates a single grouping set (`active_group_indices` subset of `node.groups`) over `input`.
// Handles empty input tables cleanly (0 rows when K > 0; 1 global row with COUNT=0 / others NULL when K == 0),
// arbitrary >16 aggregate batching with SortV2 alignment, mixed standard+extended ops, and per-agg FILTER.
void ExecuteSingleGroupingSetAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                 TcrDeviceTable &input,
                                 const std::vector<idx_t> &active_group_indices,
                                 std::vector<TcrDeviceColumn> &out_key_cols_final,
                                 std::vector<TcrDeviceColumn> &out_agg_cols_final,
                                 uint64_t &out_row_count) {
    out_key_cols_final.clear();
    out_agg_cols_final.clear();
    out_row_count = 0ULL;

    const size_t num_keys = active_group_indices.size();
    const size_t num_aggs = node.expressions.size();
    const bool wide_keys = num_keys > TQEX_GROUPED_AGG_MAX_KEYS;
    const bool shared_standard_a4 = !node.has_extended_aggs && !node.has_grouping_sets &&
                                    !wide_keys && num_keys > 1u;

    // Empty input table semantics (DuckDB 1.3.0 exact parity):
    // - Non-empty grouping set (K > 0) -> 0 rows.
    // - Empty grouping set (K == 0, ungrouped or global ROLLUP/CUBE `()`) -> 1 row with
    //   COUNT(*)/COUNT(x)/COUNT(DISTINCT x) = 0, and every other aggregate = NULL!
    if (input.row_count == 0ULL) {
        if (num_keys > 0u) {
            RecordExecutedAggVariant(state, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, false);
            return;
        }
        out_row_count = 1ULL;
        out_agg_cols_final.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const TqexGroupAggOpKind op = (a < node.extended_agg_specs.size())
                                              ? node.extended_agg_specs[a].agg_op
                                              : TQEX_GAGG_OP_COUNT_STAR;
            if (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT ||
                op == TQEX_GAGG_OP_COUNT_DISTINCT) {
                out_agg_cols_final.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0), ba.return_type, 1ULL, state.device_id));
            } else {
                out_agg_cols_final.push_back(
                    MakeAllNullColumnOnGpu(ba.return_type, 1ULL, state.device_id));
            }
        }
        RecordExecutedAggVariant(state, TQEX_GAGG_VARIANT_A0_TREE_RLE, true);
        state.RecordKernelLaunch(1ULL);
        return;
    }

    // Compact masked input upfront if any expression contains scalar `error(...)`.
    if (input.has_filter_bitmask) {
        bool need_compact = false;
        for (size_t k = 0u; !need_compact && k < num_keys; ++k) {
            const idx_t gi = active_group_indices[k];
            if (node.groups[gi] && ExprContainsErrorFunction(*node.groups[gi])) {
                need_compact = true;
            }
        }
        for (size_t a = 0u; !need_compact && a < num_aggs; ++a) {
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; !need_compact && c < ba.children.size(); ++c) {
                if (ba.children[c] && ExprContainsErrorFunction(*ba.children[c])) {
                    need_compact = true;
                }
            }
            if (!need_compact && ba.filter && ExprContainsErrorFunction(*ba.filter)) {
                need_compact = true;
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (input.row_count == 0ULL) {
                ExecuteSingleGroupingSetAgg(state, node, input, active_group_indices,
                                            out_key_cols_final, out_agg_cols_final, out_row_count);
                return;
            }
        }
    }

    const bool synthetic_count = (num_aggs == 0u);
    TcrDeviceTable work_table;
    std::vector<TcrDeviceColumn> original_keys;
    std::vector<TqexGroupKeySpec> key_specs;
    std::vector<PreparedExtAggItem> items;

    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            work_table = TcrDeviceTable();
            work_table.row_count = input.row_count;
            work_table.device_id = state.device_id;
            ShareInputFilterBitmask(input, work_table);

            key_specs.clear();
            original_keys.clear();
            key_specs.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) {
                const idx_t gi = active_group_indices[k];
                CheckNonBinaryCollationOrThrow(*node.groups[gi]);
                TcrDeviceColumn key_col = EvaluateExprOnGpu(
                    state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY);
                TqexGroupKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(key_col));
                key_specs.push_back(ks);
            }
            if (wide_keys) {
                // Rank only complete key tuples, preserving the input positions
                // referenced by the global and per-aggregate filter bitmasks.
                original_keys.swap(work_table.columns);
                work_table.columns.push_back(RankCompositeKeys(state, original_keys, {}));
                key_specs.resize(1u);
            }

            items.clear();
            items.reserve(synthetic_count ? 1u : num_aggs);
            std::vector<PackedAggregateFilter> packed_filters;

            if (synthetic_count) {
                PreparedExtAggItem dummy;
                dummy.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                dummy.return_type = LogicalType::BIGINT;
                dummy.kernel_out_type = LogicalType::BIGINT;
                dummy.kernel_out_dtype = TQEX_TCR_I64;
                items.push_back(std::move(dummy));
            } else {
                for (size_t a = 0u; a < num_aggs; ++a) {
                    if (node.expressions[a]->GetExpressionClass() !=
                        ExpressionClass::BOUND_AGGREGATE) {
                        throw InternalException("Non-aggregate expression inside AGGREGATE node");
                    }
                    const BoundAggregateExpression &ba =
                        node.expressions[a]->Cast<BoundAggregateExpression>();
                    CheckNonBinaryCollationOrThrow(ba);
                    if (ba.order_bys && !ba.order_bys->orders.empty()) {
                        throw NotImplementedException("Ordered aggregates are unsupported on GPU");
                    }

                    TcrExecExtendedAggSpec lowered_spec;
                    if (a < node.extended_agg_specs.size()) {
                        lowered_spec = node.extended_agg_specs[a];
                    } else {
                        ExtendedAggItemDesc cls_item;
                        if (!TryClassifyExtendedAggregate(ba, cls_item, true)) {
                            throw NotImplementedException(cls_item.fail_reason);
                        }
                        lowered_spec.agg_op = cls_item.agg_op;
                        lowered_spec.is_extended_op = cls_item.is_extended_op;
                        lowered_spec.has_order_arg = cls_item.has_order_arg;
                        lowered_spec.is_quantile = cls_item.is_quantile;
                        lowered_spec.quantile_q = cls_item.quantile_q;
                        lowered_spec.quantile_desc = cls_item.quantile_desc;
                        lowered_spec.ext_spec = cls_item.ext_spec;
                    }

                    PreparedExtAggItem item;
                    item.agg_op = lowered_spec.agg_op;
                    item.is_extended_op = lowered_spec.is_extended_op;
                    item.return_type = ba.return_type;
                    item.kernel_out_type = ba.return_type;
                    item.ext_spec = lowered_spec.ext_spec;
                    item.ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
                    item.ext_spec.order_col_is_non_binary_collation = 0u;
                    item.ext_spec.quantile_q = lowered_spec.quantile_q;
                    item.ext_spec.quantile_desc = lowered_spec.quantile_desc ? 1u : 0u;

                    bool need_dec_f64_cast = false;
                    bool need_ord_dec_f64_cast = false;
                    bool need_date_to_ts_cast = false;
                    bool cast_val_to_return = false;

                    switch (item.agg_op) {
                    case TQEX_GAGG_OP_COUNT_STAR:
                        item.has_value_col = false;
                        item.kernel_out_dtype = TQEX_TCR_I64;
                        break;
                    case TQEX_GAGG_OP_COUNT:
                    case TQEX_GAGG_OP_COUNT_DISTINCT:
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_I64;
                        break;
                    case TQEX_GAGG_OP_SUM_I128:
                    case TQEX_GAGG_OP_SUM_CHECKED_I128:
                    case TQEX_GAGG_OP_AVG_INTERVAL:
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_I128;
                        break;
                    case TQEX_GAGG_OP_SUM_F64:
                    case TQEX_GAGG_OP_FSUM:
                    case TQEX_GAGG_OP_FAVG:
                    case TQEX_GAGG_OP_VAR_SAMP:
                    case TQEX_GAGG_OP_VAR_POP:
                    case TQEX_GAGG_OP_STDDEV_SAMP:
                    case TQEX_GAGG_OP_STDDEV_POP:
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                        if (!ba.children.empty() &&
                            ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                            DecimalType::GetScale(ba.children[0]->return_type) > 0u) {
                            need_dec_f64_cast = true;
                        }
                        break;
                    case TQEX_GAGG_OP_AVG:
                    case TQEX_GAGG_OP_AVG_CHECKED_I128:
                    case TQEX_GAGG_OP_AVG_DISTINCT:
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                        if (!ba.children.empty() &&
                            ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL) {
                            item.decimal_post_scale =
                                DecimalType::GetScale(ba.children[0]->return_type);
                        }
                        break;
                    case TQEX_GAGG_OP_AVG_DISCRETE:
                    case TQEX_GAGG_OP_AVG_DISTINCT_DISCRETE:
                    case TQEX_GAGG_OP_AVG_TIMETZ:
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_I64;
                        break;
                    case TQEX_GAGG_OP_SUM_DISTINCT:
                        item.has_value_col = true;
                        if (ba.return_type.id() == LogicalTypeId::DOUBLE ||
                            ba.return_type.id() == LogicalTypeId::FLOAT) {
                            item.kernel_out_dtype = TQEX_TCR_F64;
                            if (!ba.children.empty() &&
                                ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                                DecimalType::GetScale(ba.children[0]->return_type) > 0u) {
                                need_dec_f64_cast = true;
                            }
                        } else {
                            item.kernel_out_dtype = TQEX_TCR_I128;
                        }
                        break;
                    case TQEX_GAGG_OP_MIN:
                    case TQEX_GAGG_OP_MAX:
                    case TQEX_GAGG_OP_FIRST:
                    case TQEX_GAGG_OP_ANY_VALUE:
                    case TQEX_GAGG_OP_LAST:
                        item.has_value_col = true;
                        if (!TryMapLogicalTypeToBridgeDType(ba.return_type,
                                                            item.kernel_out_dtype)) {
                            throw NotImplementedException("Unsupported aggregate payload type: " +
                                                          ba.return_type.ToString());
                        }
                        break;
                    case TQEX_GAGG_OP_ARG_MIN:
                    case TQEX_GAGG_OP_ARG_MAX:
                    case TQEX_GAGG_OP_ARG_MIN_NULL:
                    case TQEX_GAGG_OP_ARG_MAX_NULL:
                        item.has_value_col = true;
                        item.has_order_col = true;
                        if (ba.children.size() != 2u) {
                            throw NotImplementedException(
                                "ARG_MIN/ARG_MAX requires exactly 2 arguments");
                        }
                        if (!TryMapLogicalTypeToBridgeDType(ba.return_type,
                                                            item.kernel_out_dtype)) {
                            throw NotImplementedException("Unsupported ARG_MIN/ARG_MAX return type: " +
                                                          ba.return_type.ToString());
                        }
                        cast_val_to_return = true;
                        break;
                    case TQEX_GAGG_OP_BOOL_AND:
                    case TQEX_GAGG_OP_BOOL_OR:
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_BOOL;
                        break;
                    case TQEX_GAGG_OP_BIT_AND:
                    case TQEX_GAGG_OP_BIT_OR:
                    case TQEX_GAGG_OP_BIT_XOR:
                        item.has_value_col = true;
                        if (!TryMapLogicalTypeToBridgeDType(ba.return_type,
                                                            item.kernel_out_dtype)) {
                            throw NotImplementedException("Unsupported BIT aggregate return type: " +
                                                          ba.return_type.ToString());
                        }
                        cast_val_to_return = true;
                        break;
                    case TQEX_GAGG_OP_QUANTILE_CONT:
                        item.has_value_col = true;
                        if (!ba.children.empty() &&
                            ba.children[0]->return_type.id() == LogicalTypeId::DATE &&
                            ba.return_type.id() == LogicalTypeId::TIMESTAMP) {
                            need_date_to_ts_cast = true;
                            item.kernel_out_type = LogicalType::TIMESTAMP;
                            item.kernel_out_dtype = TQEX_TCR_I64;
                        } else if (ba.return_type.id() == LogicalTypeId::DECIMAL &&
                                   DecimalType::GetWidth(ba.return_type) <= 18u) {
                            // DuckDB 1.3.0 CastInterpolation truncates narrow DECIMAL toward zero.
                            item.kernel_out_type = LogicalType::DOUBLE;
                            item.kernel_out_dtype = TQEX_TCR_F64;
                            item.decimal_cont_quantile_trunc = true;
                        } else {
                            if (!TryMapLogicalTypeToBridgeDType(ba.return_type,
                                                                item.kernel_out_dtype)) {
                                throw NotImplementedException(
                                    "Unsupported QUANTILE_CONT return type: " +
                                    ba.return_type.ToString());
                            }
                        }
                        break;
                    case TQEX_GAGG_OP_QUANTILE_DISC:
                        item.has_value_col = true;
                        if (!TryMapLogicalTypeToBridgeDType(ba.return_type,
                                                            item.kernel_out_dtype)) {
                            throw NotImplementedException(
                                "Unsupported QUANTILE_DISC return type: " +
                                ba.return_type.ToString());
                        }
                        break;
                    case TQEX_GAGG_OP_CORR:
                    case TQEX_GAGG_OP_COVAR_POP:
                    case TQEX_GAGG_OP_COVAR_SAMP:
                        item.has_value_col = true;
                        item.has_order_col = true;
                        if (ba.children.size() != 2u) {
                            throw NotImplementedException(
                                "CORR/COVAR_POP/COVAR_SAMP requires exactly 2 arguments");
                        }
                        item.kernel_out_type = LogicalType::DOUBLE;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                        if (ba.children[0] &&
                            ba.children[0]->return_type.id() == LogicalTypeId::DECIMAL) {
                            need_dec_f64_cast = true;
                        }
                        if (ba.children[1] &&
                            ba.children[1]->return_type.id() == LogicalTypeId::DECIMAL) {
                            need_ord_dec_f64_cast = true;
                        }
                        break;
                    default:
                        throw NotImplementedException("Unsupported aggregate op kind");
                    }

                    const bool is_bivariate_op =
                        (item.agg_op == TQEX_GAGG_OP_CORR ||
                         item.agg_op == TQEX_GAGG_OP_COVAR_POP ||
                         item.agg_op == TQEX_GAGG_OP_COVAR_SAMP);

                    if (item.has_value_col) {
                        if (ba.children.empty() || !ba.children[0]) {
                            throw InternalException("Aggregate missing required value child");
                        }
                        TcrDeviceColumn val_col = EvaluateExprOnGpu(
                            state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
                        if (need_dec_f64_cast ||
                            (is_bivariate_op &&
                             val_col.logical_type.id() == LogicalTypeId::DECIMAL)) {
                            val_col = CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                        } else if (need_date_to_ts_cast) {
                            val_col = CastColumnOnGpu(state, val_col, LogicalType::TIMESTAMP);
                        } else if (cast_val_to_return && val_col.dtype != item.kernel_out_dtype) {
                            val_col = CastColumnOnGpu(state, val_col, ba.return_type);
                        }
                        if (val_col.logical_type.id() == LogicalTypeId::INTERVAL) {
                            if (item.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
                                val_col = TcrTemporalComparisonKey(state, val_col);
                            } else if (item.agg_op == TQEX_GAGG_OP_MIN || item.agg_op == TQEX_GAGG_OP_MAX) {
                                // Compare normalized intervals but return the original
                                // calendar components of the first row at the extremum.
                                item.agg_op = item.agg_op == TQEX_GAGG_OP_MIN
                                                  ? TQEX_GAGG_OP_ARG_MIN : TQEX_GAGG_OP_ARG_MAX;
                                item.ext_spec.order_col_idx =
                                    static_cast<uint32_t>(work_table.columns.size());
                                work_table.columns.push_back(TcrTemporalComparisonKey(state, val_col));
                            }
                        }
                        if (item.kernel_out_dtype == TQEX_TCR_VARCHAR) {
                            item.varchar_out_cap =
                                val_col.IsStoreRef()
                                    ? 0ULL
                                    : std::max<uint64_t>(16ULL, val_col.byte_count);
                        }
                        item.value_col_idx = static_cast<uint32_t>(work_table.columns.size());
                        work_table.columns.push_back(std::move(val_col));
                    }

                    if (item.has_order_col) {
                        if (ba.children.size() < 2u || !ba.children[1]) {
                            throw InternalException("Binary aggregate missing second child");
                        }
                        CheckNonBinaryCollationOrThrow(*ba.children[1]);
                        TcrDeviceColumn ord_col = EvaluateExprOnGpu(
                            state, input, *ba.children[1], ExprLoweringSite::AGG_INPUT);
                        if (need_ord_dec_f64_cast ||
                            (is_bivariate_op &&
                             ord_col.logical_type.id() == LogicalTypeId::DECIMAL)) {
                            ord_col = CastColumnOnGpu(state, ord_col, LogicalType::DOUBLE);
                        }
                        item.ext_spec.order_col_idx =
                            static_cast<uint32_t>(work_table.columns.size());
                        work_table.columns.push_back(std::move(ord_col));
                    }

                    if (ba.filter) {
                        const bool reusable = !ba.filter->IsVolatile() && !ba.filter->HasSubquery() &&
                                              !ba.filter->HasParameter();
                        const auto *source = reusable ? DirectFilterInput(input, *ba.filter) : nullptr;
                        if (reusable) {
                            for (const auto &prior : packed_filters) {
                                if (SameFilterInput(prior.input, source) || prior.expr->Equals(*ba.filter)) {
                                    item.filter_bitmask = items[prior.owner].filter_bitmask.Share();
                                    break;
                                }
                            }
                        }
                        if (item.filter_bitmask.Empty()) {
                            auto fcol = EvaluateExprOnGpu(state, input, *ba.filter, ExprLoweringSite::AGG_FILTER);
                            if (fcol.dtype != TQEX_TCR_BOOL)
                                fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                            item.filter_bitmask = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
                            if (reusable) packed_filters.push_back({ba.filter.get(), source, items.size()});
                        }
                        item.has_filter_mask = true;
                    }

                    items.push_back(std::move(item));
                }
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    ExecuteSingleGroupingSetAgg(state, node, input, active_group_indices,
                                                out_key_cols_final, out_agg_cols_final,
                                                out_row_count);
                    return;
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    ExecuteSingleGroupingSetAgg(state, node, input, active_group_indices,
                                                out_key_cols_final, out_agg_cols_final,
                                                out_row_count);
                    return;
                }
                continue;
            }
            throw;
        }
    }

    // Native grouped_agg requires non-empty input_table->cols even for ungrouped COUNT(*).
    if (work_table.columns.empty()) {
        work_table.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    }

    std::vector<TqexGroupAggSpec> agg_specs;
    std::vector<TqexGroupAggExtSpec> ext_specs;
    std::vector<LogicalType> out_agg_types;
    std::vector<TqexTcrDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    agg_specs.reserve(items.size());
    ext_specs.reserve(items.size());
    out_agg_types.reserve(items.size());
    out_agg_dtypes.reserve(items.size());
    out_agg_vcaps.reserve(items.size());

    for (size_t i = 0u; i < items.size(); ++i) {
        TqexGroupAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(items[i].agg_op);
        as.value_col_idx = items[i].value_col_idx;
        as.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
        as.has_filter_mask = items[i].has_filter_mask ? 1u : 0u;
        as.d_filter_bitmask_or_null =
            items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr;
        agg_specs.push_back(as);
        ext_specs.push_back(items[i].ext_spec);
        out_agg_types.push_back(items[i].kernel_out_type);
        out_agg_dtypes.push_back(items[i].kernel_out_dtype);
        out_agg_vcaps.push_back(items[i].varchar_out_cap);
    }

    const uint64_t ndv_hint =
        (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
            ? std::min<uint64_t>(input.row_count, node.estimated_cardinality)
            : 0ULL;

    std::vector<TcrDeviceColumn> raw_key_cols;
    std::vector<TcrDeviceColumn> raw_agg_cols;
    TcrDeviceBuffer representatives;
    uint64_t out_groups = 0ULL;

    if (agg_specs.size() <= TQEX_GROUPED_AGG_MAX_AGGS) {
        bool any_ext = false;
        for (size_t i = 0u; i < items.size(); ++i) {
            if (items[i].is_extended_op) {
                any_ext = true;
                break;
            }
        }
        TqexGroupAggResultDesc res_desc;
        RunExtendedAggBatchWithRetry(state, work_table, key_specs, agg_specs, ext_specs, any_ext,
                                     out_agg_types, out_agg_dtypes, out_agg_vcaps, ndv_hint, !wide_keys,
                                     raw_key_cols, raw_agg_cols, res_desc,
                                     wide_keys ? &representatives : nullptr, shared_standard_a4);
        out_groups = res_desc.out_num_groups;
    } else if (num_keys == 0u) {
        raw_agg_cols.reserve(agg_specs.size());
        for (size_t off = 0u; off < agg_specs.size(); off += TQEX_GROUPED_AGG_MAX_AGGS) {
            const size_t end =
                std::min(off + static_cast<size_t>(TQEX_GROUPED_AGG_MAX_AGGS), agg_specs.size());
            std::vector<TqexGroupAggSpec> sub_specs(agg_specs.begin() + off,
                                                    agg_specs.begin() + end);
            std::vector<TqexGroupAggExtSpec> sub_ext(ext_specs.begin() + off,
                                                     ext_specs.begin() + end);
            std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                               out_agg_types.begin() + end);
            std::vector<TqexTcrDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                 out_agg_dtypes.begin() + end);
            std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                            out_agg_vcaps.begin() + end);
            bool batch_ext = false;
            for (size_t i = off; i < end; ++i) {
                if (items[i].is_extended_op) {
                    batch_ext = true;
                    break;
                }
            }
            std::vector<TcrDeviceColumn> sub_keys;
            std::vector<TcrDeviceColumn> sub_aggs;
            TqexGroupAggResultDesc sub_res;
            RunExtendedAggBatchWithRetry(state, work_table, key_specs, sub_specs, sub_ext,
                                         batch_ext, sub_types, sub_dtypes, sub_vcaps, 0ULL, true,
                                         sub_keys, sub_aggs, sub_res);
            out_groups = sub_res.out_num_groups;
            for (size_t i = 0u; i < sub_aggs.size(); ++i) {
                raw_agg_cols.push_back(std::move(sub_aggs[i]));
            }
        }
    } else {
        // Multi-batch grouped aggregation (>16 aggs): deterministically align batches by sorting
        // each batch on all group keys via SortV2 before combining columns 1-to-1.
        std::vector<TqexSortKeySpec> align_keys(key_specs.size());
        for (size_t k = 0u; k < key_specs.size(); ++k) {
            std::memset(&align_keys[k], 0, sizeof(TqexSortKeySpec));
            align_keys[k].col_idx = static_cast<uint32_t>(k);
            align_keys[k].order_flags = TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST;
        }
        TqexSortPlanDesc align_plan;
        std::memset(&align_plan, 0, sizeof(align_plan));
        align_plan.num_keys = static_cast<uint32_t>(key_specs.size());
        align_plan.stable_tiebreak = 1u;
        align_plan.keys = &align_keys[0];

        raw_agg_cols.reserve(agg_specs.size());
        for (size_t off = 0u; off < agg_specs.size(); off += TQEX_GROUPED_AGG_MAX_AGGS) {
            const size_t end =
                std::min(off + static_cast<size_t>(TQEX_GROUPED_AGG_MAX_AGGS), agg_specs.size());
            std::vector<TqexGroupAggSpec> sub_specs(agg_specs.begin() + off,
                                                    agg_specs.begin() + end);
            std::vector<TqexGroupAggExtSpec> sub_ext(ext_specs.begin() + off,
                                                     ext_specs.begin() + end);
            std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                               out_agg_types.begin() + end);
            std::vector<TqexTcrDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                 out_agg_dtypes.begin() + end);
            std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                            out_agg_vcaps.begin() + end);
            bool batch_ext = false;
            for (size_t i = off; i < end; ++i) {
                if (items[i].is_extended_op) {
                    batch_ext = true;
                    break;
                }
            }
            std::vector<TcrDeviceColumn> sub_keys;
            std::vector<TcrDeviceColumn> sub_aggs;
            TqexGroupAggResultDesc sub_res;
            RunExtendedAggBatchWithRetry(state, work_table, key_specs, sub_specs, sub_ext,
                                         batch_ext, sub_types, sub_dtypes, sub_vcaps,
                                         off == 0u ? ndv_hint : out_groups,
                                         true, sub_keys, sub_aggs, sub_res,
                                         wide_keys && off == 0u ? &representatives : nullptr, shared_standard_a4);
            if (off == 0u) {
                out_groups = sub_res.out_num_groups;
            } else if (sub_res.out_num_groups != out_groups) {
                throw InternalException("Multi-batch extended grouped agg group count mismatch");
            }
            if (out_groups == 0ULL) {
                break;
            }

            TcrDeviceTable ktbl;
            ktbl.row_count = out_groups;
            ktbl.device_id = state.device_id;
            ktbl.columns = std::move(sub_keys);
            std::vector<TqexTcrColumnView> kviews;
            const TqexTcrTableDesc kdesc = ktbl.BuildTableDesc(kviews);
            TcrDeviceBuffer d_perm(out_groups * sizeof(uint32_t), state.device_id);
            uint64_t sorted_n = 0ULL;
            DispatchSortV2MultiKey(kdesc, align_plan, d_perm.As<uint32_t>(), &sorted_n,
                                   state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (sorted_n != out_groups)
                throw InternalException("Extended aggregate alignment lost group rows");

            if (off == 0u && wide_keys) {
                // All batches sort by the same code. Permute the first batch's
                // row ids with it, then recover the caller's complete key tuple.
                TcrDeviceColumn ids;
                ids.dtype = TQEX_TCR_U32;
                ids.logical_type = LogicalType::UINTEGER;
                ids.device_id = state.device_id;
                ids.row_count = out_groups;
                ids.data = std::move(representatives);
                auto aligned = GatherTcrColumn(ids, d_perm.As<int32_t>(), sorted_n,
                                               false, state.device_id);
                representatives = std::move(aligned.data);
            } else if (off == 0u) {
                raw_key_cols.reserve(num_keys);
                for (size_t k = 0u; k < num_keys; ++k) {
                    raw_key_cols.push_back(GatherTcrColumn(ktbl.columns[k], d_perm.As<int32_t>(),
                                                           sorted_n, false, state.device_id));
                }
            }
            for (size_t i = 0u; i < sub_aggs.size(); ++i) {
                raw_agg_cols.push_back(GatherTcrColumn(sub_aggs[i], d_perm.As<int32_t>(), sorted_n,
                                                       false, state.device_id));
            }
        }
    }

    out_row_count = out_groups;
    if (out_groups == 0ULL) {
        return;
    }

    // Finalize group key columns (cast to declared LogicalType if needed).
    out_key_cols_final.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        const idx_t gi = active_group_indices[k];
        const LogicalType &expected_t =
            (gi < node.output_types.size()) ? node.output_types[gi] : node.groups[gi]->return_type;
        TcrDeviceColumn kc = wide_keys
                                 ? GatherTcrColumn(original_keys[k], representatives.As<int32_t>(),
                                                   out_groups, false, state.device_id)
                                 : std::move(raw_key_cols[k]);
        if (kc.logical_type != expected_t) {
            kc = CastColumnOnGpu(state, kc, expected_t);
        }
        out_key_cols_final.push_back(std::move(kc));
    }

    // Finalize aggregate columns (DECIMAL AVG/AVG_DISTINCT rescaling, narrow DECIMAL
    // QUANTILE_CONT truncation, and exact DuckDB LogicalType casting).
    if (!synthetic_count) {
        out_agg_cols_final.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            TcrDeviceColumn col = std::move(raw_agg_cols[a]);
            if (items[a].decimal_post_scale > 0u) {
                col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            }
            if (items[a].decimal_cont_quantile_trunc) {
                col = TruncF64ToNarrowDecimalOnGpu(state, col, items[a].return_type);
            } else {
                TqexTcrDType expected_dt = col.dtype;
                TryMapLogicalTypeToBridgeDType(items[a].return_type, expected_dt);
                if (col.dtype != expected_dt) {
                    col = CastColumnOnGpu(state, col, items[a].return_type);
                } else {
                    col.logical_type = items[a].return_type;
                }
            }
            out_agg_cols_final.push_back(std::move(col));
        }
    }
}

} // namespace

TcrDeviceTable ConcatTcrTablesOnGpu(TcrExecRuntimeState &state,
                                    std::vector<TcrDeviceTable> &tables,
                                    const vector<LogicalType> &output_types,
                                    const vector<ColumnBinding> &output_bindings) {
    std::vector<TcrDeviceTable> non_empty;
    non_empty.reserve(tables.size());
    for (size_t i = 0u; i < tables.size(); ++i) {
        if (tables[i].row_count > 0ULL) {
            non_empty.push_back(std::move(tables[i]));
        }
    }
    if (non_empty.empty()) {
        return MakeEmptySchemaTable(output_types, output_bindings, state.device_id);
    }
    if (non_empty.size() == 1u) {
        TcrDeviceTable single = std::move(non_empty[0]);
        EnsureHostTableUploadedToGpu(state, single);
        EnsureCompactedOnGpu(single, state.device_id);
        for (size_t c = 0u; c < output_types.size() && c < single.columns.size(); ++c) {
            if (single.columns[c].logical_type != output_types[c]) {
                single.columns[c] = CastColumnOnGpu(state, single.columns[c], output_types[c]);
            }
        }
        single.bindings = output_bindings;
        return single;
    }

    // Balanced binary-tree reduction in O(total_rows * log(K)) purely on GPU.
    while (non_empty.size() > 1u) {
        std::vector<TcrDeviceTable> next_level;
        next_level.reserve((non_empty.size() + 1u) / 2u);
        for (size_t i = 0u; i < non_empty.size(); i += 2u) {
            if (i + 1u < non_empty.size()) {
                next_level.push_back(ConcatTwoTablesOnGpu(
                    state, non_empty[i], non_empty[i + 1u], output_types, output_bindings));
            } else {
                next_level.push_back(std::move(non_empty[i]));
            }
        }
        non_empty = std::move(next_level);
    }
    non_empty[0].bindings = output_bindings;
    return std::move(non_empty[0]);
}

bool TryExecuteExtendedOrGroupingSetsAggregate(TcrExecRuntimeState &state,
                                               const TcrExecNode &node,
                                               TcrDeviceTable &out_table,
                                               TcrDeviceTable *precomputed_input_or_null) {
    if (!node.has_extended_aggs && !node.has_grouping_sets &&
        node.groups.size() <= TQEX_GROUPED_AGG_MAX_KEYS &&
        (precomputed_input_or_null || !state.forced_variant.empty() ||
         !PreferSharedIntegerGroup(node))) {
        return false;
    }

    TcrDeviceTable input = precomputed_input_or_null ? std::move(*precomputed_input_or_null)
                                                      : ExecuteTcrExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);

    const size_t G = node.groups.size();
    const size_t A = node.expressions.size();
    const size_t F = node.grouping_functions.size();

    // Case 1: Single full grouping set (no GROUPING SETS / ROLLUP / CUBE / GROUPING(...)).
    if (!node.has_grouping_sets) {
        std::vector<idx_t> all_groups;
        all_groups.reserve(G);
        for (idx_t g = 0; g < G; ++g) {
            all_groups.push_back(g);
        }
        std::vector<TcrDeviceColumn> out_keys;
        std::vector<TcrDeviceColumn> out_aggs;
        uint64_t out_rows = 0ULL;
        ExecuteSingleGroupingSetAgg(state, node, input, all_groups, out_keys, out_aggs, out_rows);
        if (out_rows == 0ULL) {
            out_table =
                MakeEmptySchemaTable(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        out_table = TcrDeviceTable();
        out_table.row_count = out_rows;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.reserve(G + A);
        for (size_t k = 0u; k < out_keys.size(); ++k) {
            out_table.columns.push_back(std::move(out_keys[k]));
        }
        for (size_t a = 0u; a < out_aggs.size(); ++a) {
            out_table.columns.push_back(std::move(out_aggs[a]));
        }
        return true;
    }

    // Case 2: GROUPING SETS / ROLLUP / CUBE / GROUPING(...) bitmask materialization.
    // DuckDB 1.3.0 LogicalAggregate::GetColumnBindings() order:
    //   [groups (0..G-1), aggregates (0..A-1), grouping_functions (0..F-1)].
    vector<GroupingSet> eff_sets = node.grouping_sets;
    if (eff_sets.empty()) {
        GroupingSet full_set;
        for (idx_t g = 0; g < G; ++g) {
            full_set.insert(g);
        }
        eff_sets.push_back(std::move(full_set));
    }

    std::vector<TcrDeviceTable> per_set_tables;
    per_set_tables.reserve(eff_sets.size());

    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        const GroupingSet &gset = eff_sets[s];
        std::vector<idx_t> active_groups;
        active_groups.reserve(gset.size());
        std::unordered_map<idx_t, size_t> group_to_active_pos;
        group_to_active_pos.reserve(gset.size());
        for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
            group_to_active_pos[*it] = active_groups.size();
            active_groups.push_back(*it);
        }

        std::vector<TcrDeviceColumn> sub_keys;
        std::vector<TcrDeviceColumn> sub_aggs;
        uint64_t sub_rows = 0ULL;
        ExecuteSingleGroupingSetAgg(state, node, input, active_groups, sub_keys, sub_aggs,
                                    sub_rows);
        if (sub_rows == 0ULL) {
            continue;
        }

        TcrDeviceTable gs_tbl;
        gs_tbl.row_count = sub_rows;
        gs_tbl.device_id = state.device_id;
        gs_tbl.bindings = node.output_bindings;
        gs_tbl.columns.reserve(G + A + F);

        // 1. Group columns [0..G-1]: active key columns or GPU all-NULL padding for omitted keys.
        for (idx_t g = 0; g < G; ++g) {
            const LogicalType &gtype =
                (g < node.output_types.size()) ? node.output_types[g] : node.groups[g]->return_type;
            std::unordered_map<idx_t, size_t>::const_iterator pos_it = group_to_active_pos.find(g);
            if (pos_it != group_to_active_pos.end()) {
                gs_tbl.columns.push_back(std::move(sub_keys[pos_it->second]));
            } else {
                gs_tbl.columns.push_back(MakeAllNullColumnOnGpu(gtype, sub_rows, state.device_id));
            }
        }

        // 2. Aggregate columns [G..G+A-1].
        for (size_t a = 0u; a < A; ++a) {
            gs_tbl.columns.push_back(std::move(sub_aggs[a]));
        }

        // 3. GROUPING(...) bitmask columns [G+A..G+A+F-1] (BIGINT constant per grouping set).
        for (size_t f = 0u; f < F; ++f) {
            const int64_t gval = ComputeGroupingFunctionValue(gset, node.grouping_functions[f]);
            const LogicalType &ftype =
                (G + A + f < node.output_types.size()) ? node.output_types[G + A + f]
                                                       : LogicalType::BIGINT;
            gs_tbl.columns.push_back(
                MakeConstantColumnOnGpu(Value::BIGINT(gval), ftype, sub_rows, state.device_id));
        }

        per_set_tables.push_back(std::move(gs_tbl));
    }

    out_table = ConcatTcrTablesOnGpu(state, per_set_tables, node.output_types,
                                     node.output_bindings);
    return true;
}

} // namespace tqex
} // namespace duckdb
