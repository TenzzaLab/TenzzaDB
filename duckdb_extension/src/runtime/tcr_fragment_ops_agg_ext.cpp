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
#include "duckdb/planner/expression/bound_cast_expression.hpp"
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

// Defined in tcr_fragment_executor.cpp / tcr_fragment_ops_a.cpp.
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);
uint64_t EstimateGroupedAggNdv(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                               uint64_t input_row_count);

namespace {

// Unwraps non-try lossless widening casts into DOUBLE (from I8/I16/I32/U8/U16/U32/F32)
// or FLOAT (from I8/I16/U8/U16) so extended numeric aggregates read narrow source columns
// natively without materializing widened float buffers.
const Expression &PeelLosslessFloatCast(const Expression &expr) {
    const Expression *cur = &expr;
    while (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) {
            break;
        }
        const LogicalTypeId dst_id = cast.return_type.id();
        const LogicalTypeId src_id = cast.child->return_type.id();
        const bool lossless_to_f64 =
            (dst_id == LogicalTypeId::DOUBLE) &&
            (src_id == LogicalTypeId::TINYINT || src_id == LogicalTypeId::SMALLINT ||
             src_id == LogicalTypeId::INTEGER || src_id == LogicalTypeId::UTINYINT ||
             src_id == LogicalTypeId::USMALLINT || src_id == LogicalTypeId::UINTEGER ||
             src_id == LogicalTypeId::FLOAT);
        const bool lossless_to_f32 =
            (dst_id == LogicalTypeId::FLOAT) &&
            (src_id == LogicalTypeId::TINYINT || src_id == LogicalTypeId::SMALLINT ||
             src_id == LogicalTypeId::UTINYINT || src_id == LogicalTypeId::USMALLINT);
        if (!lossless_to_f64 && !lossless_to_f32) {
            break;
        }
        cur = cast.child.get();
    }
    return *cur;
}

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

// Direct GPU offset-copy concatenation of two non-empty flat/ref TcrDeviceTables with identical schema.
// Uses native TQEX_TCR_EW_CAT (D2D hipMemcpyAsync + bitmask concat) for fixed columns and
// TQEX_TCR_EW_CAT + exclusive prefix sum on lengths for flat VARCHAR columns (zero E3 VM / Gather).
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
        throw OutOfRangeException("ConcatTwoTablesOnGpu row count exceeds 32-bit row limit");
    }
    const uint64_t out_n = n_lhs + n_rhs;

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    const uint64_t kMaxFlatVarcharBytes = 0xF0000000ULL;

    TcrDeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = output_bindings;
    out.columns.reserve(ncols);

    for (size_t c = 0u; c < ncols; ++c) {
        TcrDeviceColumn &lc = lhs.columns[c];
        TcrDeviceColumn &rc = rhs.columns[c];
        if (lc.logical_type == output_types[c] && rc.logical_type == output_types[c] &&
            lc.IsIndexedStoreRef() && rc.IsIndexedStoreRef() &&
            lc.storage_kind == rc.storage_kind && lc.ref_table_hash == rc.ref_table_hash &&
            lc.ref_table_rows == rc.ref_table_rows && lc.ref_col_idx == rc.ref_col_idx) {
            TcrDeviceColumn dst;
            dst.logical_type = output_types[c];
            dst.dtype = lc.dtype;
            dst.row_count = out_n;
            dst.has_nulls = lc.has_nulls || rc.has_nulls;
            dst.device_id = state.device_id;
            dst.storage_kind = lc.storage_kind;
            dst.ref_table_hash = lc.ref_table_hash;
            dst.ref_table_rows = lc.ref_table_rows;
            dst.ref_col_idx = lc.ref_col_idx;
            dst.indexed_allow_null_sentinel =
                lc.indexed_allow_null_sentinel || rc.indexed_allow_null_sentinel;
            dst.indexed_row_ids.Allocate(out_n * sizeof(int32_t), state.device_id);
            TqexTcrColumnView lv, rv, dv;
            std::memset(&lv, 0, sizeof(lv)); std::memset(&rv, 0, sizeof(rv)); std::memset(&dv, 0, sizeof(dv));
            lv.data = lc.indexed_row_ids.Data(); lv.row_count = n_lhs; lv.dtype = TQEX_TCR_I32; lv.storage_kind = TQEX_TCR_STORAGE_FLAT;
            rv.data = rc.indexed_row_ids.Data(); rv.row_count = n_rhs; rv.dtype = TQEX_TCR_I32; rv.storage_kind = TQEX_TCR_STORAGE_FLAT;
            dv.data = dst.indexed_row_ids.Data(); dv.row_count = out_n; dv.dtype = TQEX_TCR_I32; dv.storage_kind = TQEX_TCR_STORAGE_FLAT;
            CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                  &dv, state.device_id),
                           "ConcatTwoTablesOnGpu:indexed_ref_cat");
            out.columns.push_back(std::move(dst));
            continue;
        }
        EnsureFlatOnGpu(lc, state.device_id);
        EnsureFlatOnGpu(rc, state.device_id);
        if (lc.logical_type != output_types[c]) lc = CastColumnOnGpu(state, lc, output_types[c]);
        if (rc.logical_type != output_types[c]) rc = CastColumnOnGpu(state, rc, output_types[c]);
        if (lc.dtype != rc.dtype) {
            throw InternalException("ConcatTwoTablesOnGpu column dtype mismatch after cast");
        }

        if (lc.dtype != TQEX_TCR_VARCHAR) {
            TcrDeviceColumn dst = AllocateDeviceColumn(output_types[c], lc.dtype, out_n, 0ULL,
                                                       true, state.device_id);
            TqexTcrColumnView lv = lc.MakeView();
            TqexTcrColumnView rv = rc.MakeView();
            if (!lc.has_nulls) {
                lv.valid_bits = nullptr;
            }
            if (!rc.has_nulls) {
                rv.valid_bits = nullptr;
            }
            TqexTcrColumnView dv = dst.MakeMutableView();
            CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                  &dv, state.device_id),
                           "ConcatTwoTablesOnGpu:fixed_cat");
            dst.row_count = out_n;
            dst.has_nulls = (dv.has_nulls != 0u);
            out.columns.push_back(std::move(dst));
            continue;
        }

        EnsureVarcharLengthsOnGpu(lc, state.device_id);
        EnsureVarcharLengthsOnGpu(rc, state.device_id);
        if (lc.byte_count > kMaxFlatVarcharBytes - rc.byte_count) {
            throw TcrFlatVarcharOverflowException(
                "ConcatTwoTablesOnGpu flat VARCHAR byte count exceeds 4 GiB limit");
        }
        const uint64_t total_bytes = lc.byte_count + rc.byte_count;
        TcrDeviceColumn dst = AllocateDeviceColumn(output_types[c], TQEX_TCR_VARCHAR, out_n,
                                                   total_bytes, true, state.device_id);

        if (total_bytes > 0ULL) {
            TqexTcrColumnView lb;
            TqexTcrColumnView rb;
            TqexTcrColumnView db;
            std::memset(&lb, 0, sizeof(lb));
            std::memset(&rb, 0, sizeof(rb));
            std::memset(&db, 0, sizeof(db));
            lb.data = lc.data.Data();
            lb.row_count = lc.byte_count;
            lb.dtype = TQEX_TCR_U8;
            lb.storage_kind = TQEX_TCR_STORAGE_FLAT;
            rb.data = rc.data.Data();
            rb.row_count = rc.byte_count;
            rb.dtype = TQEX_TCR_U8;
            rb.storage_kind = TQEX_TCR_STORAGE_FLAT;
            db.data = dst.data.Data();
            db.row_count = total_bytes;
            db.dtype = TQEX_TCR_U8;
            db.storage_kind = TQEX_TCR_STORAGE_FLAT;
            CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_CAT, nullptr, &lb, &rb, 0LL, 0LL,
                                                  &db, state.device_id),
                           "ConcatTwoTablesOnGpu:varchar_bytes_cat");
        }

        // Concatenate lengths and validity bitmasks together in one TQEX_TCR_EW_CAT call.
        TqexTcrColumnView ll;
        TqexTcrColumnView rl;
        TqexTcrColumnView dl;
        std::memset(&ll, 0, sizeof(ll));
        std::memset(&rl, 0, sizeof(rl));
        std::memset(&dl, 0, sizeof(dl));
        ll.data = lc.lengths.Data();
        ll.valid_bits =
            (lc.has_nulls && !lc.valid_bits.Empty()) ? lc.valid_bits.As<uint64_t>() : nullptr;
        ll.row_count = n_lhs;
        ll.dtype = TQEX_TCR_U32;
        ll.storage_kind = TQEX_TCR_STORAGE_FLAT;
        ll.has_nulls = lc.has_nulls ? 1u : 0u;
        rl.data = rc.lengths.Data();
        rl.valid_bits =
            (rc.has_nulls && !rc.valid_bits.Empty()) ? rc.valid_bits.As<uint64_t>() : nullptr;
        rl.row_count = n_rhs;
        rl.dtype = TQEX_TCR_U32;
        rl.storage_kind = TQEX_TCR_STORAGE_FLAT;
        rl.has_nulls = rc.has_nulls ? 1u : 0u;
        dl.data = dst.lengths.Data();
        dl.valid_bits = dst.valid_bits.As<uint64_t>();
        dl.row_count = out_n;
        dl.dtype = TQEX_TCR_U32;
        dl.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_CAT, nullptr, &ll, &rl, 0LL, 0LL, &dl,
                                              state.device_id),
                       "ConcatTwoTablesOnGpu:varchar_lengths_cat");

        // Reconstruct contiguous offsets[0..out_n] via GPU exclusive prefix sum on lengths.
        TqexTcrColumnView ps_in;
        TqexTcrColumnView ps_out;
        std::memset(&ps_in, 0, sizeof(ps_in));
        std::memset(&ps_out, 0, sizeof(ps_out));
        ps_in.data = dst.lengths.Data();
        ps_in.row_count = out_n;
        ps_in.dtype = TQEX_TCR_U32;
        ps_in.storage_kind = TQEX_TCR_STORAGE_FLAT;
        ps_out.data = dst.offsets.Data();
        ps_out.row_count = out_n;
        ps_out.dtype = TQEX_TCR_U32;
        ps_out.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(papi.prefix_sum(&ps_in, nullptr, 1u, &ps_out, state.device_id),
                       "ConcatTwoTablesOnGpu:varchar_offsets_scan");

        const uint32_t total_u32 = static_cast<uint32_t>(total_bytes);
        CheckTcrStatus(papi.memcpy_h2d(dst.offsets.As<uint32_t>() + out_n, &total_u32,
                                       sizeof(uint32_t), state.device_id),
                       "ConcatTwoTablesOnGpu:varchar_offsets_tail");

        dst.row_count = out_n;
        dst.byte_count = total_bytes;
        dst.has_nulls = (dl.has_nulls != 0u);
        out.columns.push_back(std::move(dst));
    }
    state.RecordKernelLaunch(static_cast<uint64_t>(ncols));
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

    std::vector<uint8_t> nonkey_col(work_table.columns.size(), 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].value_col_idx < nonkey_col.size()) nonkey_col[agg_specs[a].value_col_idx] = 1u;
    }
    for (size_t a = 0u; a < ext_specs.size(); ++a) {
        if (ext_specs[a].order_col_idx < nonkey_col.size()) nonkey_col[ext_specs[a].order_col_idx] = 1u;
    }
    std::vector<TcrDeviceColumn> mat_holders;
    mat_holders.reserve(work_table.columns.size());
    std::vector<TqexTcrColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        const TcrDeviceColumn &col = work_table.columns[c];
        if (col.IsIndexedStoreRef() && (batch_has_ext || nonkey_col[c] || !col.CanUseIndexedFlexStr())) {
            mat_holders.push_back(MaterializeStoreRefToFlatOnGpu(col, state.device_id));
            work_views.push_back(mat_holders.back().MakeView());
        } else {
            work_views.push_back(col.MakeViewAllowIndexed());
        }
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

// Hoists and caches identical deterministic group/value/order/filter expressions across
// aggregates and across grouping sets in the same LogicalAggregate node.
struct AggExprEvalCache {
    struct CachedCol {
        const Expression *expr;
        TcrDeviceColumn col;
    };
    struct CachedFilter {
        const Expression *expr;
        const TcrDeviceColumn *direct_input;
        TcrDeviceBuffer bitmask;
    };
    std::vector<CachedCol> cols;
    std::vector<CachedFilter> filters;

    void Clear() {
        cols.clear();
        filters.clear();
    }

    static bool IsCacheableExpr(const Expression &expr) {
        return !expr.IsVolatile() && !expr.HasSubquery() && !expr.HasParameter() &&
               !ExprContainsErrorFunction(expr);
    }

    TcrDeviceColumn EvalExprCached(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                   const Expression &expr, ExprLoweringSite site) {
        const bool cacheable = IsCacheableExpr(expr);
        if (cacheable) {
            for (size_t i = 0u; i < cols.size(); ++i) {
                if (cols[i].expr->return_type == expr.return_type && cols[i].expr->Equals(expr)) {
                    return ShareTcrColumn(cols[i].col);
                }
            }
        }
        TcrDeviceColumn evaluated = EvaluateExprOnGpu(state, input, expr, site);
        if (cacheable) {
            CachedCol entry;
            entry.expr = &expr;
            entry.col = ShareTcrColumn(evaluated);
            cols.push_back(std::move(entry));
        }
        return evaluated;
    }

    TcrDeviceBuffer EvalFilterBitmaskCached(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                            const Expression &filter_expr) {
        const bool cacheable = IsCacheableExpr(filter_expr);
        const TcrDeviceColumn *source =
            cacheable ? DirectFilterInput(input, filter_expr) : nullptr;
        if (cacheable) {
            for (size_t i = 0u; i < filters.size(); ++i) {
                if (SameFilterInput(filters[i].direct_input, source) ||
                    filters[i].expr->Equals(filter_expr)) {
                    return filters[i].bitmask.Share();
                }
            }
        }
        TcrDeviceColumn fcol =
            EvaluateExprOnGpu(state, input, filter_expr, ExprLoweringSite::AGG_FILTER);
        if (fcol.dtype != TQEX_TCR_BOOL) {
            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
        }
        TcrDeviceBuffer mask = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
        if (cacheable) {
            CachedFilter entry;
            entry.expr = &filter_expr;
            entry.direct_input = source;
            entry.bitmask = mask.Share();
            filters.push_back(std::move(entry));
        }
        return mask;
    }
};

// Evaluates AVG from rolled-up (sum, count) columns safely on GPU without division by zero.
TcrDeviceColumn FinalizeRollupAvgOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &sum_col,
                                       const TcrDeviceColumn &cnt_col, uint8_t decimal_post_scale,
                                       const LogicalType &return_type) {
    if (sum_col.row_count == 0ULL) {
        TqexTcrDType dt = TQEX_TCR_F64;
        TryMapLogicalTypeToBridgeDType(return_type, dt);
        return AllocateDeviceColumn(return_type, dt, 0ULL, 0ULL, true, state.device_id);
    }
    TcrDeviceColumn sum_f64 =
        (sum_col.dtype == TQEX_TCR_F64 && sum_col.logical_type == LogicalType::DOUBLE)
            ? ShareTcrColumn(sum_col)
            : CastColumnOnGpu(state, sum_col, LogicalType::DOUBLE);
    TcrDeviceColumn cnt_f64 =
        (cnt_col.dtype == TQEX_TCR_F64 && cnt_col.logical_type == LogicalType::DOUBLE)
            ? ShareTcrColumn(cnt_col)
            : CastColumnOnGpu(state, cnt_col, LogicalType::DOUBLE);

    int64_t zero_bits = 0LL;
    int64_t one_bits = 0LL;
    const double zero_d = 0.0;
    const double one_d = 1.0;
    std::memcpy(&zero_bits, &zero_d, sizeof(zero_bits));
    std::memcpy(&one_bits, &one_d, sizeof(one_bits));

    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 7u;
    prog.output_reg = 6u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 7u;
    SetExtExprInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_F64);
    SetExtExprInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_F64);
    SetExtExprInstr(prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_F64, zero_bits);
    SetExtExprInstr(prog.instructions[3], TQEX_EOP_CONSTANT, 3, 0, 0, 0, TQEX_TCR_F64, one_bits);
    SetExtExprInstr(prog.instructions[4], TQEX_EOP_GREATER_THAN, 4, 1, 2, 0, TQEX_TCR_BOOL);
    SetExtExprInstr(prog.instructions[5], TQEX_EOP_CASE_WHEN, 5, 4, 1, 3, TQEX_TCR_F64);
    SetExtExprInstr(prog.instructions[6], TQEX_EOP_DIVIDE, 6, 0, 5, 0, TQEX_TCR_F64);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    TcrDeviceColumn avg_col = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
    if (decimal_post_scale > 0u) {
        avg_col = ScaleDecimalF64OnGpu(state, avg_col, decimal_post_scale);
    }
    TqexTcrDType expected_dt = avg_col.dtype;
    TryMapLogicalTypeToBridgeDType(return_type, expected_dt);
    if (avg_col.dtype != expected_dt) {
        avg_col = CastColumnOnGpu(state, avg_col, return_type);
    } else {
        avg_col.logical_type = return_type;
    }
    return avg_col;
}

struct RollupAggPlanItem {
    TqexGroupAggOpKind orig_op;
    TqexGroupAggOpKind finest_op0;
    TqexGroupAggOpKind rollup_op0;
    LogicalType finest_type0;
    TqexTcrDType finest_dtype0;
    LogicalType rollup_type0;
    TqexTcrDType rollup_dtype0;
    size_t partial_idx0;
    bool has_second_partial; // true for AVG -> (SUM, COUNT)
    size_t partial_idx1;
    LogicalType return_type;
    uint8_t decimal_post_scale;
    bool need_dec_f64_cast;
    bool cast_val_to_return;

    RollupAggPlanItem()
        : orig_op(TQEX_GAGG_OP_COUNT_STAR),
          finest_op0(TQEX_GAGG_OP_COUNT_STAR),
          rollup_op0(TQEX_GAGG_OP_SUM_I128),
          finest_type0(LogicalType::BIGINT),
          finest_dtype0(TQEX_TCR_I64),
          rollup_type0(LogicalType::HUGEINT),
          rollup_dtype0(TQEX_TCR_I128),
          partial_idx0(0u),
          has_second_partial(false),
          partial_idx1(0u),
          return_type(LogicalType::BIGINT),
          decimal_post_scale(0u),
          need_dec_f64_cast(false),
          cast_val_to_return(false) {}
};

// Executes GROUPING SETS / ROLLUP / CUBE by computing the unique finest grouping set S_max ONCE
// over the input table, then rolling up the tiny G_max-row intermediate table for every coarser set.
bool TryExecuteFinestSetRollup(TcrExecRuntimeState &state, const TcrExecNode &node,
                               TcrDeviceTable &input, const vector<GroupingSet> &eff_sets,
                               AggExprEvalCache &expr_cache, TcrDeviceTable &out_table) {
    if (eff_sets.size() < 2u || input.row_count == 0ULL) {
        return false;
    }

    // 1. Identify a unique finest grouping set S_max that is a superset of every set in eff_sets.
    size_t finest_idx = 0u;
    for (size_t s = 1u; s < eff_sets.size(); ++s) {
        if (eff_sets[s].size() > eff_sets[finest_idx].size()) {
            finest_idx = s;
        }
    }
    const GroupingSet &finest_set = eff_sets[finest_idx];
    if (finest_set.empty() || finest_set.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
        return false;
    }
    for (size_t s = 0u; s < eff_sets.size(); ++s) {
        for (GroupingSet::const_iterator it = eff_sets[s].begin(); it != eff_sets[s].end(); ++it) {
            if (finest_set.find(*it) == finest_set.end()) {
                return false;
            }
        }
    }

    // 2. Verify every aggregate is algebraically decomposable and fits in one native agg batch.
    const size_t G = node.groups.size();
    const size_t A = node.expressions.size();
    const size_t F = node.grouping_functions.size();
    std::vector<RollupAggPlanItem> plan_items;
    plan_items.reserve(A);
    size_t total_partials = 0u;

    for (size_t a = 0u; a < A; ++a) {
        if (node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(ba);

        TqexGroupAggOpKind op = TQEX_GAGG_OP_COUNT_STAR;
        if (a < node.extended_agg_specs.size()) {
            op = node.extended_agg_specs[a].agg_op;
        } else {
            ExtendedAggItemDesc cls_item;
            if (!TryClassifyExtendedAggregate(ba, cls_item, true)) {
                return false;
            }
            op = cls_item.agg_op;
        }

        RollupAggPlanItem item;
        item.orig_op = op;
        item.return_type = ba.return_type;
        item.partial_idx0 = total_partials;

        const LogicalType *child0_t =
            (!ba.children.empty() && ba.children[0]) ? &ba.children[0]->return_type : nullptr;
        if (child0_t && child0_t->id() == LogicalTypeId::SQLNULL) {
            return false;
        }

        switch (op) {
        case TQEX_GAGG_OP_COUNT_STAR:
            item.finest_op0 = TQEX_GAGG_OP_COUNT_STAR;
            item.rollup_op0 = TQEX_GAGG_OP_SUM_I128;
            item.finest_type0 = LogicalType::BIGINT;
            item.finest_dtype0 = TQEX_TCR_I64;
            item.rollup_type0 = LogicalType::HUGEINT;
            item.rollup_dtype0 = TQEX_TCR_I128;
            total_partials += 1u;
            break;
        case TQEX_GAGG_OP_COUNT:
            if (!child0_t) return false;
            item.finest_op0 = TQEX_GAGG_OP_COUNT;
            item.rollup_op0 = TQEX_GAGG_OP_SUM_I128;
            item.finest_type0 = LogicalType::BIGINT;
            item.finest_dtype0 = TQEX_TCR_I64;
            item.rollup_type0 = LogicalType::HUGEINT;
            item.rollup_dtype0 = TQEX_TCR_I128;
            total_partials += 1u;
            break;
        case TQEX_GAGG_OP_SUM_I128:
            if (!child0_t) return false;
            item.finest_op0 = TQEX_GAGG_OP_SUM_I128;
            item.rollup_op0 = TQEX_GAGG_OP_SUM_I128;
            item.finest_type0 = LogicalType::HUGEINT;
            item.finest_dtype0 = TQEX_TCR_I128;
            item.rollup_type0 = LogicalType::HUGEINT;
            item.rollup_dtype0 = TQEX_TCR_I128;
            total_partials += 1u;
            break;
        case TQEX_GAGG_OP_SUM_F64:
            if (!child0_t) return false;
            item.finest_op0 = TQEX_GAGG_OP_SUM_F64;
            item.rollup_op0 = TQEX_GAGG_OP_SUM_F64;
            item.finest_type0 = LogicalType::DOUBLE;
            item.finest_dtype0 = TQEX_TCR_F64;
            item.rollup_type0 = LogicalType::DOUBLE;
            item.rollup_dtype0 = TQEX_TCR_F64;
            if (child0_t->id() == LogicalTypeId::DECIMAL &&
                DecimalType::GetScale(*child0_t) > 0u) {
                item.need_dec_f64_cast = true;
            }
            total_partials += 1u;
            break;
        case TQEX_GAGG_OP_AVG: {
            if (!child0_t) return false;
            TqexTcrDType cdt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(*child0_t, cdt)) return false;
            if (child0_t->id() == LogicalTypeId::INTERVAL ||
                child0_t->id() == LogicalTypeId::TIME_TZ || cdt == TQEX_TCR_VARCHAR ||
                cdt == TQEX_TCR_I128) {
                return false;
            }
            const bool is_float_in = (cdt == TQEX_TCR_F32 || cdt == TQEX_TCR_F64);
            item.finest_op0 = is_float_in ? TQEX_GAGG_OP_SUM_F64 : TQEX_GAGG_OP_SUM_I128;
            item.rollup_op0 = item.finest_op0;
            item.finest_type0 = is_float_in ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            item.finest_dtype0 = is_float_in ? TQEX_TCR_F64 : TQEX_TCR_I128;
            item.rollup_type0 = item.finest_type0;
            item.rollup_dtype0 = item.finest_dtype0;
            if (child0_t->id() == LogicalTypeId::DECIMAL) {
                item.decimal_post_scale = DecimalType::GetScale(*child0_t);
            }
            item.has_second_partial = true;
            item.partial_idx1 = total_partials + 1u;
            total_partials += 2u;
            break;
        }
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            if (!child0_t || child0_t->id() == LogicalTypeId::INTERVAL) return false;
            TqexTcrDType rdt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(ba.return_type, rdt)) return false;
            item.finest_op0 = op;
            item.rollup_op0 = op;
            item.finest_type0 = ba.return_type;
            item.finest_dtype0 = rdt;
            item.rollup_type0 = ba.return_type;
            item.rollup_dtype0 = rdt;
            total_partials += 1u;
            break;
        }
        case TQEX_GAGG_OP_BOOL_AND:
        case TQEX_GAGG_OP_BOOL_OR:
            if (!child0_t) return false;
            item.finest_op0 = op;
            item.rollup_op0 = op;
            item.finest_type0 = LogicalType::BOOLEAN;
            item.finest_dtype0 = TQEX_TCR_BOOL;
            item.rollup_type0 = LogicalType::BOOLEAN;
            item.rollup_dtype0 = TQEX_TCR_BOOL;
            total_partials += 1u;
            break;
        case TQEX_GAGG_OP_BIT_AND:
        case TQEX_GAGG_OP_BIT_OR:
        case TQEX_GAGG_OP_BIT_XOR: {
            if (!child0_t) return false;
            TqexTcrDType rdt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(ba.return_type, rdt)) return false;
            item.finest_op0 = op;
            item.rollup_op0 = op;
            item.finest_type0 = ba.return_type;
            item.finest_dtype0 = rdt;
            item.rollup_type0 = ba.return_type;
            item.rollup_dtype0 = rdt;
            item.cast_val_to_return = true;
            total_partials += 1u;
            break;
        }
        default:
            return false;
        }
        plan_items.push_back(item);
    }

    const bool synthetic_count = (A == 0u);
    if (!synthetic_count && total_partials > TQEX_GROUPED_AGG_MAX_AGGS) {
        return false;
    }

    // 3. Build ordered list of finest grouping keys.
    std::vector<idx_t> finest_groups;
    finest_groups.reserve(finest_set.size());
    std::unordered_map<idx_t, size_t> finest_group_pos;
    finest_group_pos.reserve(finest_set.size());
    for (GroupingSet::const_iterator it = finest_set.begin(); it != finest_set.end(); ++it) {
        finest_group_pos[*it] = finest_groups.size();
        finest_groups.push_back(*it);
    }

    // Compact masked input upfront if any expression contains scalar `error(...)`.
    if (input.has_filter_bitmask) {
        bool need_compact = false;
        for (size_t k = 0u; !need_compact && k < finest_groups.size(); ++k) {
            const idx_t gi = finest_groups[k];
            if (node.groups[gi] && ExprContainsErrorFunction(*node.groups[gi])) {
                need_compact = true;
            }
        }
        for (size_t a = 0u; !need_compact && a < A; ++a) {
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
            expr_cache.Clear();
            if (input.row_count == 0ULL) {
                return false;
            }
        }
    }

    // 4. Evaluate finest grouping set S_max ONCE over input table with CSE!
    TcrDeviceTable finest_work;
    std::vector<TqexGroupKeySpec> finest_key_specs;
    std::vector<TqexGroupAggSpec> finest_agg_specs;
    std::vector<TqexGroupAggExtSpec> finest_ext_specs;
    std::vector<LogicalType> finest_out_types;
    std::vector<TqexTcrDType> finest_out_dtypes;
    std::vector<uint64_t> finest_out_vcaps;
    std::vector<TcrDeviceBuffer> owned_filters;
    bool finest_has_ext = false;

    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            finest_work = TcrDeviceTable();
            finest_work.row_count = input.row_count;
            finest_work.device_id = state.device_id;
            ShareInputFilterBitmask(input, finest_work);
            finest_key_specs.clear();
            finest_agg_specs.clear();
            finest_ext_specs.clear();
            finest_out_types.clear();
            finest_out_dtypes.clear();
            finest_out_vcaps.clear();
            owned_filters.clear();
            finest_has_ext = false;

            for (size_t k = 0u; k < finest_groups.size(); ++k) {
                const idx_t gi = finest_groups[k];
                CheckNonBinaryCollationOrThrow(*node.groups[gi]);
                TcrDeviceColumn kc = expr_cache.EvalExprCached(
                    state, input, *node.groups[gi], ExprLoweringSite::GROUP_BY_KEY);
                TqexGroupKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(finest_work.columns.size());
                finest_work.columns.push_back(std::move(kc));
                finest_key_specs.push_back(ks);
            }

            if (synthetic_count) {
                TqexGroupAggSpec as;
                std::memset(&as, 0, sizeof(as));
                as.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                as.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
                TqexGroupAggExtSpec es;
                std::memset(&es, 0, sizeof(es));
                es.order_col_idx = std::numeric_limits<uint32_t>::max();
                finest_agg_specs.push_back(as);
                finest_ext_specs.push_back(es);
                finest_out_types.push_back(LogicalType::BIGINT);
                finest_out_dtypes.push_back(TQEX_TCR_I64);
                finest_out_vcaps.push_back(0ULL);
            } else {
                for (size_t a = 0u; a < A; ++a) {
                    const BoundAggregateExpression &ba =
                        node.expressions[a]->Cast<BoundAggregateExpression>();
                    const RollupAggPlanItem &it = plan_items[a];
                    uint32_t vcol_idx = 0u;
                    uint64_t vcap = 0ULL;
                    if (it.finest_op0 != TQEX_GAGG_OP_COUNT_STAR) {
                        TcrDeviceColumn vc = expr_cache.EvalExprCached(
                            state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
                        if (it.need_dec_f64_cast) {
                            vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
                        } else if (it.cast_val_to_return && vc.dtype != it.finest_dtype0) {
                            vc = CastColumnOnGpu(state, vc, it.return_type);
                        }
                        if (it.finest_dtype0 == TQEX_TCR_VARCHAR) {
                            vcap = vc.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vc.byte_count);
                        }
                        vcol_idx = static_cast<uint32_t>(finest_work.columns.size());
                        finest_work.columns.push_back(std::move(vc));
                    }

                    uint64_t *fmask_ptr = nullptr;
                    uint8_t has_fmask = 0u;
                    if (ba.filter) {
                        TcrDeviceBuffer fm =
                            expr_cache.EvalFilterBitmaskCached(state, input, *ba.filter);
                        fmask_ptr = fm.As<uint64_t>();
                        has_fmask = 1u;
                        owned_filters.push_back(std::move(fm));
                    }

                    TqexGroupAggSpec as0;
                    std::memset(&as0, 0, sizeof(as0));
                    as0.agg_op = static_cast<int32_t>(it.finest_op0);
                    as0.value_col_idx = vcol_idx;
                    as0.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
                    as0.has_filter_mask = has_fmask;
                    as0.d_filter_bitmask_or_null = fmask_ptr;
                    TqexGroupAggExtSpec es0;
                    std::memset(&es0, 0, sizeof(es0));
                    es0.order_col_idx = std::numeric_limits<uint32_t>::max();
                    if (it.finest_op0 >= TQEX_GAGG_OP_ARG_MIN) {
                        finest_has_ext = true;
                    }
                    finest_agg_specs.push_back(as0);
                    finest_ext_specs.push_back(es0);
                    finest_out_types.push_back(it.finest_type0);
                    finest_out_dtypes.push_back(it.finest_dtype0);
                    finest_out_vcaps.push_back(vcap);

                    if (it.has_second_partial) {
                        TqexGroupAggSpec as1;
                        std::memset(&as1, 0, sizeof(as1));
                        as1.agg_op = TQEX_GAGG_OP_COUNT;
                        as1.value_col_idx = vcol_idx;
                        as1.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
                        as1.has_filter_mask = has_fmask;
                        as1.d_filter_bitmask_or_null = fmask_ptr;
                        finest_agg_specs.push_back(as1);
                        finest_ext_specs.push_back(es0);
                        finest_out_types.push_back(LogicalType::BIGINT);
                        finest_out_dtypes.push_back(TQEX_TCR_I64);
                        finest_out_vcaps.push_back(0ULL);
                    }
                }
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                expr_cache.Clear();
                if (input.row_count == 0ULL) {
                    return false;
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                expr_cache.Clear();
                if (input.row_count == 0ULL) {
                    return false;
                }
                continue;
            }
            throw;
        }
    }

    const uint64_t ndv_hint = EstimateGroupedAggNdv(state, node, input.row_count);

    std::vector<TcrDeviceColumn> finest_key_cols;
    std::vector<TcrDeviceColumn> finest_partial_cols;
    TqexGroupAggResultDesc finest_res;
    RunExtendedAggBatchWithRetry(state, finest_work, finest_key_specs, finest_agg_specs,
                                 finest_ext_specs, finest_has_ext, finest_out_types,
                                 finest_out_dtypes, finest_out_vcaps, ndv_hint, true,
                                 finest_key_cols, finest_partial_cols, finest_res);
    const uint64_t finest_rows = finest_res.out_num_groups;

    // Handle 0 surviving rows after global filter (exact DuckDB empty-table global `()` semantics).
    if (finest_rows == 0ULL) {
        std::vector<TcrDeviceTable> empty_global_tables;
        for (size_t s = 0u; s < eff_sets.size(); ++s) {
            if (!eff_sets[s].empty()) {
                continue;
            }
            TcrDeviceTable gs_tbl;
            gs_tbl.row_count = 1ULL;
            gs_tbl.device_id = state.device_id;
            gs_tbl.bindings = node.output_bindings;
            gs_tbl.columns.reserve(G + A + F);
            for (idx_t g = 0; g < G; ++g) {
                const LogicalType &gtype = (g < node.output_types.size())
                                               ? node.output_types[g]
                                               : node.groups[g]->return_type;
                gs_tbl.columns.push_back(MakeAllNullColumnOnGpu(gtype, 1ULL, state.device_id));
            }
            for (size_t a = 0u; a < A; ++a) {
                const RollupAggPlanItem &it = plan_items[a];
                if (it.orig_op == TQEX_GAGG_OP_COUNT_STAR || it.orig_op == TQEX_GAGG_OP_COUNT) {
                    gs_tbl.columns.push_back(MakeConstantColumnOnGpu(
                        Value::BIGINT(0), it.return_type, 1ULL, state.device_id));
                } else {
                    gs_tbl.columns.push_back(
                        MakeAllNullColumnOnGpu(it.return_type, 1ULL, state.device_id));
                }
            }
            for (size_t f = 0u; f < F; ++f) {
                const int64_t gval =
                    ComputeGroupingFunctionValue(eff_sets[s], node.grouping_functions[f]);
                const LogicalType &ftype = (G + A + f < node.output_types.size())
                                               ? node.output_types[G + A + f]
                                               : LogicalType::BIGINT;
                gs_tbl.columns.push_back(
                    MakeConstantColumnOnGpu(Value::BIGINT(gval), ftype, 1ULL, state.device_id));
            }
            empty_global_tables.push_back(std::move(gs_tbl));
        }
        out_table = ConcatTcrTablesOnGpu(state, empty_global_tables, node.output_types,
                                         node.output_bindings);
        return true;
    }

    // Cast finest key columns once to their declared output types.
    for (size_t k = 0u; k < finest_groups.size(); ++k) {
        const idx_t gi = finest_groups[k];
        const LogicalType &expected_t =
            (gi < node.output_types.size()) ? node.output_types[gi] : node.groups[gi]->return_type;
        if (finest_key_cols[k].logical_type != expected_t) {
            finest_key_cols[k] = CastColumnOnGpu(state, finest_key_cols[k], expected_t);
        }
    }

    // Build the compact G_max-row intermediate table [finest_keys..., finest_partials...].
    TcrDeviceTable finest_tbl;
    finest_tbl.row_count = finest_rows;
    finest_tbl.device_id = state.device_id;
    const size_t k_finest = finest_key_cols.size();
    finest_tbl.columns.reserve(k_finest + finest_partial_cols.size());
    for (size_t k = 0u; k < k_finest; ++k) {
        finest_tbl.columns.push_back(ShareTcrColumn(finest_key_cols[k]));
    }
    for (size_t p = 0u; p < finest_partial_cols.size(); ++p) {
        finest_tbl.columns.push_back(ShareTcrColumn(finest_partial_cols[p]));
    }

    if (finest_rows <= 4096ULL && !synthetic_count && !finest_has_ext && eff_sets.size() >= 2u) {
        std::vector<TinyHostRollupAggSpec> hspecs(A);
        for (size_t a = 0u; a < A; ++a) {
            hspecs[a].orig_op = plan_items[a].orig_op;
            hspecs[a].rollup_op0 = plan_items[a].rollup_op0;
            hspecs[a].partial_idx0 = plan_items[a].partial_idx0;
            hspecs[a].partial_idx1 = plan_items[a].partial_idx1;
            hspecs[a].has_second_partial = plan_items[a].has_second_partial;
            hspecs[a].decimal_post_scale = plan_items[a].decimal_post_scale;
            hspecs[a].return_type = plan_items[a].return_type;
        }
        std::vector<std::vector<int64_t>> gvals(eff_sets.size(), std::vector<int64_t>(F, 0LL));
        for (size_t s = 0u; s < eff_sets.size(); ++s) {
            for (size_t f = 0u; f < F; ++f) {
                gvals[s][f] = ComputeGroupingFunctionValue(eff_sets[s], node.grouping_functions[f]);
            }
        }
        if (TryFinishTinyRollupOnHost(state, finest_tbl, k_finest, G, finest_group_pos, eff_sets,
                                      hspecs, gvals, node.output_types, node.output_bindings,
                                      out_table)) {
            return true;
        }
    }

    // Pre-build rollup agg specs over finest_tbl (reused for every coarser set).
    std::vector<TqexGroupAggSpec> rollup_agg_specs;
    std::vector<TqexGroupAggExtSpec> rollup_ext_specs;
    std::vector<LogicalType> rollup_out_types;
    std::vector<TqexTcrDType> rollup_out_dtypes;
    std::vector<uint64_t> rollup_out_vcaps;
    bool rollup_has_ext = false;

    if (synthetic_count) {
        TqexGroupAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = TQEX_GAGG_OP_COUNT_STAR;
        as.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
        TqexGroupAggExtSpec es;
        std::memset(&es, 0, sizeof(es));
        es.order_col_idx = std::numeric_limits<uint32_t>::max();
        rollup_agg_specs.push_back(as);
        rollup_ext_specs.push_back(es);
        rollup_out_types.push_back(LogicalType::BIGINT);
        rollup_out_dtypes.push_back(TQEX_TCR_I64);
        rollup_out_vcaps.push_back(0ULL);
    } else {
        for (size_t a = 0u; a < A; ++a) {
            const RollupAggPlanItem &it = plan_items[a];
            TqexGroupAggSpec as0;
            std::memset(&as0, 0, sizeof(as0));
            as0.agg_op = static_cast<int32_t>(it.rollup_op0);
            as0.value_col_idx = static_cast<uint32_t>(k_finest + it.partial_idx0);
            as0.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
            TqexGroupAggExtSpec es0;
            std::memset(&es0, 0, sizeof(es0));
            es0.order_col_idx = std::numeric_limits<uint32_t>::max();
            if (it.rollup_op0 >= TQEX_GAGG_OP_ARG_MIN) {
                rollup_has_ext = true;
            }
            uint64_t vcap = 0ULL;
            if (it.rollup_dtype0 == TQEX_TCR_VARCHAR) {
                vcap = std::max<uint64_t>(16ULL, finest_partial_cols[it.partial_idx0].byte_count);
            }
            rollup_agg_specs.push_back(as0);
            rollup_ext_specs.push_back(es0);
            rollup_out_types.push_back(it.rollup_type0);
            rollup_out_dtypes.push_back(it.rollup_dtype0);
            rollup_out_vcaps.push_back(vcap);

            if (it.has_second_partial) {
                TqexGroupAggSpec as1;
                std::memset(&as1, 0, sizeof(as1));
                as1.agg_op = TQEX_GAGG_OP_SUM_I128;
                as1.value_col_idx = static_cast<uint32_t>(k_finest + it.partial_idx1);
                as1.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
                rollup_agg_specs.push_back(as1);
                rollup_ext_specs.push_back(es0);
                rollup_out_types.push_back(LogicalType::HUGEINT);
                rollup_out_dtypes.push_back(TQEX_TCR_I128);
                rollup_out_vcaps.push_back(0ULL);
            }
        }
    }

    // Finalize finest aggregate columns once (reused if finest set appears multiple times).
    std::vector<TcrDeviceColumn> finest_final_aggs;
    finest_final_aggs.reserve(A);
    for (size_t a = 0u; a < A; ++a) {
        const RollupAggPlanItem &it = plan_items[a];
        if (it.orig_op == TQEX_GAGG_OP_AVG) {
            finest_final_aggs.push_back(FinalizeRollupAvgOnGpu(
                state, finest_partial_cols[it.partial_idx0], finest_partial_cols[it.partial_idx1],
                it.decimal_post_scale, it.return_type));
        } else {
            TcrDeviceColumn col = ShareTcrColumn(finest_partial_cols[it.partial_idx0]);
            TqexTcrDType expected_dt = col.dtype;
            TryMapLogicalTypeToBridgeDType(it.return_type, expected_dt);
            if (col.dtype != expected_dt) {
                col = CastColumnOnGpu(state, col, it.return_type);
            } else {
                col.logical_type = it.return_type;
            }
            finest_final_aggs.push_back(std::move(col));
        }
    }

    // 5. Materialize every grouping set s by either reusing finest_tbl or rolling up finest_tbl.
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

        uint64_t sub_rows = 0ULL;
        std::vector<TcrDeviceColumn> sub_keys;
        std::vector<TcrDeviceColumn> sub_aggs;

        if (gset == finest_set) {
            sub_rows = finest_rows;
            sub_keys.reserve(active_groups.size());
            for (size_t k = 0u; k < active_groups.size(); ++k) {
                sub_keys.push_back(ShareTcrColumn(finest_key_cols[finest_group_pos[active_groups[k]]]));
            }
            sub_aggs.reserve(A);
            for (size_t a = 0u; a < A; ++a) {
                sub_aggs.push_back(ShareTcrColumn(finest_final_aggs[a]));
            }
        } else {
            std::vector<TqexGroupKeySpec> sub_key_specs;
            sub_key_specs.reserve(active_groups.size());
            for (size_t k = 0u; k < active_groups.size(); ++k) {
                TqexGroupKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(finest_group_pos[active_groups[k]]);
                sub_key_specs.push_back(ks);
            }
            std::vector<TcrDeviceColumn> rolled_partials;
            TqexGroupAggResultDesc sub_res;
            RunExtendedAggBatchWithRetry(state, finest_tbl, sub_key_specs, rollup_agg_specs,
                                         rollup_ext_specs, rollup_has_ext, rollup_out_types,
                                         rollup_out_dtypes, rollup_out_vcaps,
                                         std::min<uint64_t>(finest_rows, 65536ULL), true, sub_keys,
                                         rolled_partials, sub_res);
            sub_rows = sub_res.out_num_groups;
            if (sub_rows == 0ULL) {
                continue;
            }
            for (size_t k = 0u; k < active_groups.size(); ++k) {
                const idx_t gi = active_groups[k];
                const LogicalType &expected_t = (gi < node.output_types.size())
                                                    ? node.output_types[gi]
                                                    : node.groups[gi]->return_type;
                if (sub_keys[k].logical_type != expected_t) {
                    sub_keys[k] = CastColumnOnGpu(state, sub_keys[k], expected_t);
                }
            }
            sub_aggs.reserve(A);
            for (size_t a = 0u; a < A; ++a) {
                const RollupAggPlanItem &it = plan_items[a];
                if (it.orig_op == TQEX_GAGG_OP_AVG) {
                    sub_aggs.push_back(FinalizeRollupAvgOnGpu(
                        state, rolled_partials[it.partial_idx0], rolled_partials[it.partial_idx1],
                        it.decimal_post_scale, it.return_type));
                } else {
                    TcrDeviceColumn col = std::move(rolled_partials[it.partial_idx0]);
                    TqexTcrDType expected_dt = col.dtype;
                    TryMapLogicalTypeToBridgeDType(it.return_type, expected_dt);
                    if (col.dtype != expected_dt) {
                        col = CastColumnOnGpu(state, col, it.return_type);
                    } else {
                        col.logical_type = it.return_type;
                    }
                    sub_aggs.push_back(std::move(col));
                }
            }
        }

        TcrDeviceTable gs_tbl;
        gs_tbl.row_count = sub_rows;
        gs_tbl.device_id = state.device_id;
        gs_tbl.bindings = node.output_bindings;
        gs_tbl.columns.reserve(G + A + F);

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
        for (size_t a = 0u; a < A; ++a) {
            gs_tbl.columns.push_back(std::move(sub_aggs[a]));
        }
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

// Evaluates a single grouping set (`active_group_indices` subset of `node.groups`) over `input`.
// Handles empty input tables cleanly (0 rows when K > 0; 1 global row with COUNT=0 / others NULL when K == 0),
// arbitrary >16 aggregate batching with SortV2 alignment, mixed standard+extended ops, and per-agg FILTER.
void ExecuteSingleGroupingSetAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                 TcrDeviceTable &input,
                                 const std::vector<idx_t> &active_group_indices,
                                 AggExprEvalCache &expr_cache,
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
            expr_cache.Clear();
            if (input.row_count == 0ULL) {
                ExecuteSingleGroupingSetAgg(state, node, input, active_group_indices, expr_cache,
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
                TcrDeviceColumn key_col = expr_cache.EvalExprCached(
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
                work_table.columns.push_back(AssignCompositeGroupIdsHash(state, original_keys));
                key_specs.resize(1u);
            }

            items.clear();
            items.reserve(synthetic_count ? 1u : num_aggs);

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
                        const bool peel_val_cast =
                            !need_dec_f64_cast && !need_date_to_ts_cast && !cast_val_to_return &&
                            !item.decimal_cont_quantile_trunc &&
                            (is_bivariate_op || item.agg_op == TQEX_GAGG_OP_VAR_SAMP ||
                             item.agg_op == TQEX_GAGG_OP_VAR_POP ||
                             item.agg_op == TQEX_GAGG_OP_STDDEV_SAMP ||
                             item.agg_op == TQEX_GAGG_OP_STDDEV_POP ||
                             item.agg_op == TQEX_GAGG_OP_QUANTILE_CONT ||
                             item.agg_op == TQEX_GAGG_OP_QUANTILE_DISC);
                        const Expression &eff_val_expr =
                            peel_val_cast ? PeelLosslessFloatCast(*ba.children[0])
                                          : *ba.children[0];
                        TcrDeviceColumn val_col;
                        if (item.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT ||
                            !TryEvalCompositeDistinctArgOnGpu(state, input, eff_val_expr,
                                                              val_col)) {
                            val_col = expr_cache.EvalExprCached(
                                state, input, eff_val_expr, ExprLoweringSite::AGG_INPUT);
                        }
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
                            } else if (item.agg_op == TQEX_GAGG_OP_MIN ||
                                       item.agg_op == TQEX_GAGG_OP_MAX) {
                                // Compare normalized intervals but return the original
                                // calendar components of the first row at the extremum.
                                item.agg_op = item.agg_op == TQEX_GAGG_OP_MIN
                                                  ? TQEX_GAGG_OP_ARG_MIN
                                                  : TQEX_GAGG_OP_ARG_MAX;
                                item.ext_spec.order_col_idx =
                                    static_cast<uint32_t>(work_table.columns.size());
                                work_table.columns.push_back(
                                    TcrTemporalComparisonKey(state, val_col));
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
                        const Expression &eff_ord_expr =
                            (is_bivariate_op && !need_ord_dec_f64_cast)
                                ? PeelLosslessFloatCast(*ba.children[1])
                                : *ba.children[1];
                        TcrDeviceColumn ord_col = expr_cache.EvalExprCached(
                            state, input, eff_ord_expr, ExprLoweringSite::AGG_INPUT);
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
                        item.filter_bitmask =
                            expr_cache.EvalFilterBitmaskCached(state, input, *ba.filter);
                        item.has_filter_mask = true;
                    }

                    items.push_back(std::move(item));
                }
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                expr_cache.Clear();
                if (input.row_count == 0ULL) {
                    ExecuteSingleGroupingSetAgg(state, node, input, active_group_indices,
                                                expr_cache, out_key_cols_final, out_agg_cols_final,
                                                out_row_count);
                    return;
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                expr_cache.Clear();
                if (input.row_count == 0ULL) {
                    ExecuteSingleGroupingSetAgg(state, node, input, active_group_indices,
                                                expr_cache, out_key_cols_final, out_agg_cols_final,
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
    AggExprEvalCache expr_cache;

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
        ExecuteSingleGroupingSetAgg(state, node, input, all_groups, expr_cache, out_keys, out_aggs,
                                    out_rows);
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

    // Fast path: Finest-Set Rollup computes S_max ONCE over input and rolls up the tiny G_max
    // intermediate table for every coarser grouping set.
    if (TryExecuteFinestSetRollup(state, node, input, eff_sets, expr_cache, out_table)) {
        return true;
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
        ExecuteSingleGroupingSetAgg(state, node, input, active_groups, expr_cache, sub_keys,
                                    sub_aggs, sub_rows);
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
