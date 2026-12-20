// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational execution operators (Part B):
//   Hash / Range / NLJ Joins (J1..J6 + Bloom pushdown + all 8 SQL join kinds),
//   Correlated DelimJoin / DelimGet, Materialized CTE / CTERef,
//   Window Functions (TcrWindow), and Bag/Set Operations (TcrSetOps).
// Strict -std=c++11.

#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_composite_keys.hpp"
#include "runtime/tcr_fragment_ops_agg_ext.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "runtime/tcr_fragment_ops_join_sip.hpp"
#include "runtime/tcr_fragment_ops_window_ext.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

// Host-backed tiny table helpers (defined in tcr_fragment_executor.cpp & tcr_fragment_ops_a.cpp).
bool IsHostBackedTcrTable(const TcrDeviceTable &tbl);
shared_ptr<ColumnDataCollection> GetHostBackedCollection(const TcrExecRuntimeState &state,
                                                         const TcrDeviceTable &tbl);
TcrDeviceTable MakeHostBackedTcrTable(TcrExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings);
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);
bool TryExecuteHostProjectionOnCollection(TcrExecRuntimeState &state, const TcrExecNode &node,
                                          const ColumnDataCollection &in_coll,
                                          const vector<ColumnBinding> &in_bindings,
                                          ColumnDataCollection &out_collection);

namespace {

inline uint64_t PackBindingKeyB(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(b.column_index);
}

// Late-materialization hook for bounded TOP_N over JOIN: captures source tables + winning
// join pair row-ID buffers and gathers ONLY sort-key bindings across all join output rows.
struct JoinLateMatContext {
    const TcrExecNode *target_join_node;
    std::unordered_set<uint64_t> needed_binds;
    bool captured;
    uint64_t out_n;
    bool lhs_nullable;
    bool rhs_nullable;
    TcrDeviceTable lhs_src;
    TcrDeviceTable rhs_src;
    TcrDeviceBuffer d_lhs_ids;
    TcrDeviceBuffer d_rhs_ids;
    JoinLateMatContext()
        : target_join_node(nullptr),
          captured(false),
          out_n(0ULL),
          lhs_nullable(false),
          rhs_nullable(false) {}
};

thread_local JoinLateMatContext *g_active_join_late_mat = nullptr;

struct ScopedJoinLateMatGuard {
    JoinLateMatContext *prev;
    explicit ScopedJoinLateMatGuard(JoinLateMatContext *ctx) : prev(g_active_join_late_mat) {
        g_active_join_late_mat = ctx;
    }
    ~ScopedJoinLateMatGuard() { g_active_join_late_mat = prev; }
};

bool TryCaptureJoinLateMatOutput(const TcrExecNode &node, const TcrDeviceTable &lhs_src,
                                 const TcrDeviceTable &rhs_src,
                                 const TcrDeviceBuffer &lhs_ids_buf, const int32_t *lhs_ids_ptr,
                                 const TcrDeviceBuffer &rhs_ids_buf, const int32_t *rhs_ids_ptr,
                                 uint64_t out_n, bool lhs_nullable, bool rhs_nullable,
                                 int32_t device_id, TcrDeviceTable &out_key_tbl) {
    JoinLateMatContext *ctx = g_active_join_late_mat;
    if (ctx == nullptr || ctx->target_join_node != &node || ctx->captured || out_n == 0ULL ||
        out_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    if (lhs_ids_buf.Empty() || rhs_ids_buf.Empty() ||
        lhs_ids_buf.As<int32_t>() != lhs_ids_ptr || rhs_ids_buf.As<int32_t>() != rhs_ids_ptr) {
        return false;
    }
    const size_t lhs_cnt =
        node.left_projection_map.empty() ? lhs_src.columns.size() : node.left_projection_map.size();
    const size_t rhs_cnt =
        node.right_projection_map.empty() ? rhs_src.columns.size() : node.right_projection_map.size();
    if (lhs_cnt + rhs_cnt != node.output_bindings.size()) {
        return false;
    }

    out_key_tbl = TcrDeviceTable();
    out_key_tbl.row_count = out_n;
    out_key_tbl.device_id = device_id;
    out_key_tbl.bindings.reserve(ctx->needed_binds.size());
    out_key_tbl.columns.reserve(ctx->needed_binds.size());

    for (size_t i = 0u; i < lhs_cnt; ++i) {
        const ColumnBinding &b = node.output_bindings[i];
        if (ctx->needed_binds.count(PackBindingKeyB(b)) == 0u) continue;
        const size_t src_c =
            node.left_projection_map.empty() ? i : static_cast<size_t>(node.left_projection_map[i]);
        if (src_c >= lhs_src.columns.size()) return false;
        out_key_tbl.bindings.push_back(b);
        out_key_tbl.columns.push_back(
            GatherTcrColumn(lhs_src.columns[src_c], lhs_ids_ptr, out_n, lhs_nullable, device_id));
    }
    for (size_t i = 0u; i < rhs_cnt; ++i) {
        const ColumnBinding &b = node.output_bindings[lhs_cnt + i];
        if (ctx->needed_binds.count(PackBindingKeyB(b)) == 0u) continue;
        const size_t src_c =
            node.right_projection_map.empty() ? i : static_cast<size_t>(node.right_projection_map[i]);
        if (src_c >= rhs_src.columns.size()) return false;
        out_key_tbl.bindings.push_back(b);
        out_key_tbl.columns.push_back(
            GatherTcrColumn(rhs_src.columns[src_c], rhs_ids_ptr, out_n, rhs_nullable, device_id));
    }

    ctx->lhs_src = ShareTcrTable(lhs_src);
    ctx->rhs_src = ShareTcrTable(rhs_src);
    ctx->d_lhs_ids = lhs_ids_buf.Share();
    ctx->d_rhs_ids = rhs_ids_buf.Share();
    ctx->out_n = out_n;
    ctx->lhs_nullable = lhs_nullable;
    ctx->rhs_nullable = rhs_nullable;
    ctx->captured = true;
    return true;
}

TcrDeviceTable MakeEmptyTableFromSchemaB(const vector<LogicalType> &types,
                                         const vector<ColumnBinding> &bindings,
                                         int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

uint8_t FlipRangeOp(uint8_t cmp_op) {
    switch (cmp_op) {
    case TQEX_JOIN_CMP_LT:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_GT);
    case TQEX_JOIN_CMP_LE:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_GE);
    case TQEX_JOIN_CMP_GT:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_LT);
    case TQEX_JOIN_CMP_GE:
        return static_cast<uint8_t>(TQEX_JOIN_CMP_LE);
    default:
        return cmp_op;
    }
}

struct ScopedJoinBloomFilter {
    TqexJoinBloomFilterHandle handle;
    bool active;

    ScopedJoinBloomFilter() : active(false) {
        std::memset(&handle, 0, sizeof(handle));
    }
    ~ScopedJoinBloomFilter() {
        if (active) {
            const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
            if (api.hash_join_v2_destroy_bloom != nullptr) {
                (void)api.hash_join_v2_destroy_bloom(&handle);
            }
            active = false;
        }
    }

    ScopedJoinBloomFilter(const ScopedJoinBloomFilter &) = delete;
    ScopedJoinBloomFilter &operator=(const ScopedJoinBloomFilter &) = delete;
};

struct ScopedDelimStackGuard {
    std::vector<const TcrDeviceTable *> &stack;

    ScopedDelimStackGuard(std::vector<const TcrDeviceTable *> &st, const TcrDeviceTable *tbl)
        : stack(st) {
        stack.push_back(tbl);
    }
    ~ScopedDelimStackGuard() {
        if (!stack.empty()) {
            stack.pop_back();
        }
    }
};

void SetJoinInstr(TqexExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
                  uint8_t s2, uint8_t rtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = rtype;
    ins.imm_i64 = imm_i64;
}

// Appends projected columns from `src` (applying `proj_map` if non-empty) gathered via `d_ids`.
void AppendProjectedGatheredCols(const TcrDeviceTable &src, const vector<idx_t> &proj_map,
                                 const int32_t *d_ids, uint64_t out_rows,
                                 bool allow_null_sentinel, int32_t device_id,
                                 TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(
                GatherTcrColumn(src.columns[c], d_ids, out_rows, allow_null_sentinel, device_id));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            const idx_t src_c = proj_map[i];
            dst.columns.push_back(GatherTcrColumn(src.columns[src_c], d_ids, out_rows,
                                                  allow_null_sentinel, device_id));
        }
    }
}

void AppendProjectedClonedCols(const TcrDeviceTable &src, const vector<idx_t> &proj_map,
                               int32_t /*device_id*/, TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(ShareTcrColumn(src.columns[c]));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            dst.columns.push_back(ShareTcrColumn(src.columns[proj_map[i]]));
        }
    }
}

bool CollectJoinColRefBindings(const Expression &expr,
                               std::unordered_set<uint64_t> &bindings_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        bindings_out.insert(PackBindingKeyB(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectJoinColRefBindings(child, bindings_out)) {
            ok = false;
        }
    });
    return ok;
}

// Native key and residual descriptors are independent of the projected result.
// Keep the original tables alive for the final row-id gather and share only
// those bindings actually read by the predicate.
bool ProjectJoinInputs(const TcrDeviceTable &source, const std::unordered_set<uint64_t> &used,
                       TcrDeviceTable &out) {
    out.row_count = source.row_count;
    out.device_id = source.device_id;
    for (size_t i = 0; i < source.bindings.size(); ++i) {
        if (!used.count(PackBindingKeyB(source.bindings[i]))) continue;
        if (i >= source.columns.size()) return false;
        out.bindings.push_back(source.bindings[i]);
        out.columns.push_back(ShareTcrColumn(source.columns[i]));
    }
    return true;
}

// The spec evaluator has full-width comparison registers. Admit only an
// already typed Boolean comparison tree here, never a cast or arithmetic that
// would require different rounding, overflow or branch semantics.
bool TryLowerWideJoinComparison(const Expression &predicate, const TcrDeviceTable &build,
                                const TcrDeviceTable &probe, TqexExprProgramDesc &program) {
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    const auto lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.uses_int128 || !lowered.string_ops.empty() ||
        lowered.program.output_dtype != TQEX_TCR_BOOL || lowered.program.collation_is_non_binary ||
        lowered.program.max_live_regs > TQEX_EXPR_MAX_REGISTERS ||
        lowered.program.num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS ||
        build.columns.size() + probe.columns.size() > 32u) return false;
    program = lowered.program;
    program.num_inputs = static_cast<uint8_t>(build.columns.size() + probe.columns.size());
    for (uint16_t pc = 0; pc < program.num_instructions; ++pc) {
        auto &ins = program.instructions[pc];
        switch (ins.opcode) {
        case TQEX_EOP_COLUMN: {
            if (ins.src0_reg >= lowered.inputs.size()) return false;
            const auto &input = lowered.inputs[ins.src0_reg];
            if (input.is_bound_ref) return false;
            idx_t index = 0;
            if (build.FindColumnByBinding(input.binding, index)) {
                ins.src0_reg = static_cast<uint8_t>(index);
            } else if (probe.FindColumnByBinding(input.binding, index)) {
                ins.src0_reg = static_cast<uint8_t>(build.columns.size() + index);
            } else return false;
            break;
        }
        case TQEX_EOP_REFERENCE: case TQEX_EOP_CONSTANT:
        case TQEX_EOP_EQUAL: case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN: case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN: case TQEX_EOP_GREATER_THAN_OR_EQUAL:
        case TQEX_EOP_IS_DISTINCT_FROM: case TQEX_EOP_IS_NOT_DISTINCT_FROM:
        case TQEX_EOP_IS_NULL: case TQEX_EOP_IS_NOT_NULL:
        case TQEX_EOP_OR: case TQEX_EOP_AND: case TQEX_EOP_NOT:
            break;
        default: return false;
        }
    }
    return true;
}

TcrDeviceBuffer MapCompactedJoinRowIdsOnGpu(TcrExecRuntimeState &state,
                                            const TcrDeviceBuffer &d_orig_ids, uint64_t orig_count,
                                            const int32_t *d_match_ids, uint64_t match_count,
                                            bool allow_null_sentinel = false) {
    TcrDeviceBuffer d_mapped;
    if (match_count == 0ULL) {
        return d_mapped;
    }
    d_mapped.Allocate(match_count * sizeof(int32_t), state.device_id);
    TqexTcrColumnView src_v;
    std::memset(&src_v, 0, sizeof(src_v));
    src_v.data = d_orig_ids.Data();
    src_v.row_count = orig_count;
    src_v.dtype = TQEX_TCR_I32;
    src_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

    TcrDeviceBuffer d_valid;
    TqexTcrColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.data = d_mapped.Data();
    dst_v.row_count = match_count;
    dst_v.dtype = TQEX_TCR_I32;
    dst_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
    if (allow_null_sentinel) {
        d_valid.Allocate(BitmaskWordCount(match_count) * sizeof(uint64_t), state.device_id);
        dst_v.valid_bits = d_valid.As<uint64_t>();
        dst_v.has_nulls = 1u;
    }

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(
        papi.gather(&src_v, d_match_ids, match_count, allow_null_sentinel ? 1u : 0u, &dst_v,
                    state.device_id),
        "ExecuteJoinNode:map_late_probe_ids");
    state.RecordKernelLaunch(1ULL);

    if (!allow_null_sentinel) {
        return d_mapped;
    }

    // Restore -1 sentinel wherever gather produced NULL (from an unmatched -1 join row ID)
    // so downstream GatherTcrColumn(..., allow_null_sentinel=true) emits SQL NULL cleanly.
    TcrDeviceColumn tmp_col;
    tmp_col.logical_type = LogicalType::INTEGER;
    tmp_col.dtype = TQEX_TCR_I32;
    tmp_col.row_count = match_count;
    tmp_col.has_nulls = true;
    tmp_col.device_id = state.device_id;
    tmp_col.data = std::move(d_mapped);
    tmp_col.valid_bits = std::move(d_valid);

    TqexExprProgramDesc coal_prog;
    std::memset(&coal_prog, 0, sizeof(coal_prog));
    coal_prog.num_instructions = 3;
    coal_prog.output_reg = 2;
    coal_prog.output_dtype = TQEX_TCR_I32;
    coal_prog.num_inputs = 1;
    coal_prog.max_live_regs = 3;
    SetJoinInstr(coal_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_I32);
    SetJoinInstr(coal_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0, TQEX_TCR_I32, -1LL);
    SetJoinInstr(coal_prog.instructions[2], TQEX_EOP_COALESCE, 2, 0, 1, 0, TQEX_TCR_I32);
    std::vector<const TcrDeviceColumn *> cin(1u, &tmp_col);
    TcrDeviceColumn coal_col =
        RunCompiledProgramOnGpu(state, coal_prog, cin, LogicalType::INTEGER);
    return std::move(coal_col.data);
}

// Compacts ONLY columns referenced by `join_conditions` + `join_predicate` into `thin_out`,
// keeping unreferenced wide VARCHAR payload columns uncompacted for late gather after join.
bool TryLateCompactMaskedJoinSide(TcrExecRuntimeState &state, const TcrExecNode &node,
                                  size_t side_idx, TcrDeviceTable &orig_tbl,
                                  TcrDeviceTable &thin_out, TcrDeviceBuffer &d_surv_ids_out,
                                  uint64_t &surviving_out) {
    if (!orig_tbl.has_filter_bitmask || orig_tbl.columns.size() < 2u ||
        node.join_conditions.empty()) {
        return false;
    }
    std::unordered_set<uint64_t> ref_binds;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const Expression *ex = (side_idx == 0u) ? node.join_conditions[k].left.get()
                                                : node.join_conditions[k].right.get();
        if (!ex || !CollectJoinColRefBindings(*ex, ref_binds)) return false;
    }
    if (node.join_predicate != nullptr &&
        !CollectJoinColRefBindings(*node.join_predicate, ref_binds)) {
        return false;
    }
    if (ref_binds.empty()) return false;
    std::vector<size_t> ref_cols;
    for (size_t c = 0u; c < orig_tbl.bindings.size() && c < orig_tbl.columns.size(); ++c) {
        if (ref_binds.find(PackBindingKeyB(orig_tbl.bindings[c])) != ref_binds.end()) {
            ref_cols.push_back(c);
        }
    }
    if (ref_cols.empty() || ref_cols.size() >= orig_tbl.columns.size()) {
        return false;
    }
    surviving_out = 0ULL;
    if (orig_tbl.has_filter_surviving_count && orig_tbl.filter_surviving_count == 0ULL) {
        d_surv_ids_out.Reset();
    } else if (orig_tbl.has_filter_surviving_count && !orig_tbl.filter_surviving_row_ids.Empty()) {
        surviving_out = orig_tbl.filter_surviving_count;
        d_surv_ids_out = orig_tbl.filter_surviving_row_ids.Share();
    } else {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        const uint64_t alloc_n = orig_tbl.has_filter_surviving_count
                                     ? std::max<uint64_t>(1ULL, orig_tbl.filter_surviving_count)
                                     : orig_tbl.row_count;
        d_surv_ids_out.Allocate(alloc_n * sizeof(uint32_t), state.device_id);
        CheckTcrStatus(papi.select_nonzero(nullptr, orig_tbl.filter_bitmask.As<uint64_t>(),
                                           orig_tbl.row_count, d_surv_ids_out.As<uint32_t>(),
                                           &surviving_out, state.device_id),
                       "ExecuteJoinNode:late_compact_select_nonzero");
        state.RecordKernelLaunch(1ULL);
    }
    if (surviving_out == orig_tbl.row_count) {
        orig_tbl.has_filter_bitmask = false;
        orig_tbl.filter_bitmask.Reset();
        orig_tbl.has_filter_surviving_count = false;
        return false;
    }
    thin_out.row_count = surviving_out;
    thin_out.device_id = state.device_id;
    thin_out.bindings.reserve(ref_cols.size());
    thin_out.columns.reserve(ref_cols.size());
    for (size_t i = 0u; i < ref_cols.size(); ++i) {
        const size_t c = ref_cols[i];
        thin_out.bindings.push_back(orig_tbl.bindings[c]);
        if (surviving_out == 0ULL) {
            thin_out.columns.push_back(AllocateDeviceColumn(
                orig_tbl.columns[c].logical_type, orig_tbl.columns[c].dtype, 0ULL, 0ULL, true,
                state.device_id));
        } else {
            thin_out.columns.push_back(GatherTcrColumn(
                orig_tbl.columns[c], d_surv_ids_out.As<int32_t>(), surviving_out, false,
                state.device_id));
        }
    }
    return true;
}

} // namespace

void RecordExecutedJoinVariant(TcrExecRuntimeState &state, int32_t executed_variant) {
    const auto variant = static_cast<TqexJoinVariant>(executed_variant);
    const char *id = JoinVariantToRegistryId(variant);
    if (!*id) throw InternalException("Native join returned an unknown physical variant");
    state.RecordVariant(id, JoinVariantToFamily(variant));
}

// Core join executor shared by COMPARISON_JOIN, ANY_JOIN, CROSS_PRODUCT, DELIM_JOIN,
// and F5 SIP pushdown (`tcr_fragment_ops_join_sip.cpp`).
TcrDeviceTable ExecuteJoinOnTables(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   const TcrDeviceTable &lhs_table,
                                   const TcrDeviceTable &rhs_table,
                                   const LateProbePayloadOverride *late_override,
                                   const TqexJoinBloomFilterHandle *sip_bloom,
                                   bool sip_bloom_on_lhs) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoinV2()) {
        throw NotImplementedException(
            "Zero-LibTorch hash_join_v2 symbols unavailable in libtqex_rocm_fast.so");
    }

    TqexJoinKind join_kind = TQEX_JOIN_INNER;
    bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides)) {
        throw NotImplementedException("Unsupported SQL JoinType in GPU executor");
    }

    int32_t forced_join_hint = TQEX_JOIN_VARIANT_AUTO;
    const bool has_forced_join = TryParseForcedJoinVariant(state.forced_variant, forced_join_hint);

    // For INNER joins, put the smaller unmasked side on the build side (enables J1 SMEM
    // broadcast whenever either side has <= 4096 rows), NEVER moving a masked table onto build
    // and honoring any caller-supplied SIP Bloom's exact build side.
    bool inner_swapped = false;
    if (join_kind == TQEX_JOIN_INNER && !flipped_sides && !lhs_table.has_filter_bitmask) {
        const bool rhs_masked = rhs_table.has_filter_bitmask;
        const bool lhs_smaller = lhs_table.row_count < rhs_table.row_count;
        const bool prefer_lhs_build =
            rhs_masked || (sip_bloom != nullptr ? sip_bloom_on_lhs : lhs_smaller);
        if (prefer_lhs_build && (!has_forced_join || IsCoreJoinVariant(forced_join_hint))) {
            inner_swapped = true;
        }
    }
    const bool swapped = flipped_sides || inner_swapped;

    // Logical probe = LHS (unless swapped -> RHS); logical build = RHS (unless swapped -> LHS).
    const TcrDeviceTable &probe_src = swapped ? rhs_table : lhs_table;
    const TcrDeviceTable &build_src = swapped ? lhs_table : rhs_table;
    if (build_src.has_filter_bitmask) {
        throw InternalException("ExecuteJoinOnTables received an uncompacted build filter bitmask");
    }

    const size_t key_count = node.join_conditions.size();
    if (key_count > UINT32_MAX || probe_src.columns.size() > UINT32_MAX - key_count ||
        build_src.columns.size() > UINT32_MAX - key_count) {
        throw NotImplementedException("Join key or column count exceeds the descriptor index range");
    }
    const bool wide_keys = key_count > TQEX_HASH_JOIN_MAX_KEYS;
    if (wide_keys && has_forced_join && !IsCoreJoinVariant(forced_join_hint)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
    }

    TcrDeviceTable pred_probe, pred_build;
    TqexExprProgramDesc residual_prog{};
    bool has_inline_residual = false, post_filter_residual = false, needs_wide_registers = false;
    if (node.join_predicate) {
        const auto &pred = *node.join_predicate;
        CheckNonBinaryCollationOrThrow(pred);
        std::unordered_set<uint64_t> used;
        if (CollectJoinColRefBindings(pred, used) && ProjectJoinInputs(build_src, used, pred_build) &&
            ProjectJoinInputs(probe_src, used, pred_probe)) {
            has_inline_residual = TryLowerJoinResidualProgram(pred, pred_build, pred_probe, residual_prog);
            if (!has_inline_residual && (!has_forced_join || !IsCoreJoinVariant(forced_join_hint))) {
                needs_wide_registers = TryLowerWideJoinComparison(pred, pred_build, pred_probe, residual_prog);
                has_inline_residual = needs_wide_registers;
            }
        }
        if (!has_inline_residual) {
            if (join_kind != TQEX_JOIN_INNER) {
                throw NotImplementedException("Complex non-inline residual predicate on outer/semi/anti/mark/single join");
            }
            post_filter_residual = true;
        }
    }
    const size_t base_build_cols = has_inline_residual ? pred_build.columns.size() : 0u;
    const size_t base_probe_cols = has_inline_residual ? pred_probe.columns.size() : 0u;
    if (has_inline_residual) {
        // Layout: [build residual, build keys, probe residual, probe keys].
        const uint64_t count = uint64_t(base_build_cols) + base_probe_cols + 2ULL * key_count;
        if (count > UINT8_MAX) throw NotImplementedException("Join predicate exceeds expression addressing range");
        for (uint16_t pc = 0; pc < residual_prog.num_instructions; ++pc) {
            auto &ins = residual_prog.instructions[pc];
            if (ins.opcode == TQEX_EOP_COLUMN && ins.src0_reg >= base_build_cols) {
                ins.src0_reg = static_cast<uint8_t>(ins.src0_reg + key_count);
            }
        }
        residual_prog.num_inputs = static_cast<uint8_t>(count);
    }

    std::vector<TcrDeviceColumn> extra_probe_keys;
    std::vector<TcrDeviceColumn> extra_build_keys;
    std::vector<TqexTcrColumnView> probe_views;
    std::vector<TqexTcrColumnView> build_views;
    probe_views.reserve(base_probe_cols + key_count);
    build_views.reserve(base_build_cols + key_count);
    for (size_t c = 0; c < base_probe_cols; ++c) {
        if (pred_probe.columns[c].IsStoreRef()) EnsureFlatOnGpu(pred_probe.columns[c], state.device_id);
        probe_views.push_back(pred_probe.columns[c].MakeView());
    }
    for (size_t c = 0; c < base_build_cols; ++c) {
        if (pred_build.columns[c].IsStoreRef()) EnsureFlatOnGpu(pred_build.columns[c], state.device_id);
        build_views.push_back(pred_build.columns[c].MakeView());
    }

    std::vector<TqexJoinKeySpec> key_specs;
    key_specs.reserve(node.join_conditions.size());
    extra_probe_keys.reserve(node.join_conditions.size());
    extra_build_keys.reserve(node.join_conditions.size());

    uint32_t num_equi = 0u;
    uint32_t num_non_equi = 0u;
    uint32_t ndf_mask = 0u;
    bool ordinary_equality = true;

    for (size_t k = 0; k < node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);

        TqexJoinRangeOp range_op = TQEX_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, range_op, is_ndf)) {
            throw NotImplementedException("Unsupported join comparison operator");
        }

        // Evaluate condition left on lhs_table and right on rhs_table.
        TcrDeviceColumn l_key =
            EvaluateExprOnGpu(state, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        TcrDeviceColumn r_key =
            EvaluateExprOnGpu(state, rhs_table, *cond.right, ExprLoweringSite::JOIN_RESIDUAL);

        if (l_key.dtype != r_key.dtype) {
            r_key = CastColumnOnGpu(state, r_key, l_key.logical_type);
        }

        uint8_t cmp_u8 = static_cast<uint8_t>(range_op);
        if (swapped) {
            cmp_u8 = FlipRangeOp(cmp_u8);
            extra_build_keys.push_back(std::move(l_key));
            extra_probe_keys.push_back(std::move(r_key));
        } else {
            extra_probe_keys.push_back(std::move(l_key));
            extra_build_keys.push_back(std::move(r_key));
        }

        const uint32_t p_idx = static_cast<uint32_t>(probe_views.size());
        const uint32_t b_idx = static_cast<uint32_t>(build_views.size());
        TqexTcrColumnView placeholder_view;
        std::memset(&placeholder_view, 0, sizeof(placeholder_view));
        probe_views.push_back(placeholder_view);
        build_views.push_back(placeholder_view);

        TqexJoinKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.build_col_idx = b_idx;
        ks.probe_col_idx = p_idx;
        ks.is_not_distinct_from = is_ndf ? 1u : 0u;
        ks.cmp_op = cmp_u8;
        key_specs.push_back(ks);

        if (cmp_u8 == TQEX_JOIN_CMP_EQ) {
            ++num_equi;
        } else {
            ++num_non_equi;
        }
        if (is_ndf) ndf_mask |= JoinNullSafeBit(k);
        ordinary_equality &= cmp_u8 == TQEX_JOIN_CMP_EQ && !is_ndf;
    }
    if (!SupportsJoinKeyLayout(join_kind, key_count, num_equi != 0u, node.join_predicate != nullptr,
                               ordinary_equality)) {
        throw NotImplementedException("Unsupported comparison join predicate or key descriptor count");
    }

    // Decide Core (J1/J2/J3) vs Spec (J4/J5/J6) routing.
    // Route pure-equi SEMI / ANTI and ordinary-equality no-residual MARK into Core
    // (getting J1 SMEM broadcast, build dedup, L2-batched J3, direct probe_fmask,
    // and 12.5 MB 1-bit/row bitmask output without duplicate Bloom builds).
    bool use_spec = false;
    int32_t variant_hint = TQEX_JOIN_VARIANT_AUTO;
    if (has_forced_join) {
        if (!JoinVariantSupportsKeys(forced_join_hint, num_equi > 0u, num_non_equi > 0u, key_count)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
        }
        variant_hint = forced_join_hint;
        use_spec = !IsCoreJoinVariant(variant_hint);
    } else {
        const bool mark_needs_spec =
            (join_kind == TQEX_JOIN_MARK) && (!ordinary_equality || has_inline_residual);
        use_spec = !wide_keys && (needs_wide_registers || num_equi == 0u || num_non_equi > 0u ||
                                  mark_needs_spec);
    }

    // Keep complete resident columns (including Tier-2 IndexedStoreRef FlexStr keys) as zero-copy refs.
    for (size_t k = 0; k < extra_probe_keys.size(); ++k) {
        if (JoinNeedsFlatKey(extra_probe_keys[k], state.device_id, use_spec)) {
            EnsureFlatOnGpu(extra_probe_keys[k], state.device_id);
        }
        probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeViewAllowIndexed();
    }
    for (size_t k = 0; k < extra_build_keys.size(); ++k) {
        if (JoinNeedsFlatKey(extra_build_keys[k], state.device_id, use_spec)) {
            EnsureFlatOnGpu(extra_build_keys[k], state.device_id);
        }
        build_views[base_build_cols + k] = extra_build_keys[k].MakeViewAllowIndexed();
    }
    TqexTcrTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(build_views.size());
    build_desc.row_count = build_src.row_count;
    build_desc.cols = build_views.empty() ? nullptr : build_views.data();

    TqexTcrTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size());
    probe_desc.row_count = probe_src.row_count;
    probe_desc.cols = probe_views.empty() ? nullptr : probe_views.data();

    // Reuse caller-provided L2-bounded SIP Bloom on Core & Spec without rebuilding!
    if (sip_bloom &&
        (sip_bloom->device_id != state.device_id ||
         sip_bloom->build_row_count != build_src.row_count ||
         sip_bloom->bloom_fp_pct > 50u ||
         (sip_bloom_on_lhs != swapped) ||
         num_equi == 0u || wide_keys)) {
        sip_bloom = nullptr;
    }

    // Build optional L2-bounded Blocked Bloom & ZoneMap filter for Spec J4 when not supplied.
    ScopedJoinBloomFilter bloom;
    const bool want_spec_bloom =
        use_spec && num_equi > 0u && !wide_keys &&
        (variant_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM ||
         (variant_hint == TQEX_JOIN_VARIANT_AUTO &&
          (join_kind == TQEX_JOIN_SEMI || join_kind == TQEX_JOIN_ANTI ||
           join_kind == TQEX_JOIN_MARK)));
    if (want_spec_bloom && !sip_bloom) {
        const int32_t brc = api.hash_join_v2_build_bloom(
            &build_desc, &key_specs[0], static_cast<uint32_t>(key_specs.size()), &bloom.handle,
            state.device_id);
        if (brc == TQEX_JOIN_OK) {
            bloom.active = true;
            state.RecordKernelLaunch(1ULL);
        } else if (variant_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM) {
            ThrowOnJoinV2Status(brc);
        }
    }
    const TqexJoinBloomFilterHandle *active_bloom = nullptr;
    if (sip_bloom != nullptr) {
        active_bloom = sip_bloom;
    } else if (bloom.active &&
               (variant_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM ||
                bloom.handle.bloom_fp_pct <= 50u)) {
        active_bloom = &bloom.handle;
    }

    const bool is_mark = (join_kind == TQEX_JOIN_MARK);
    const bool is_semi_anti = (join_kind == TQEX_JOIN_SEMI || join_kind == TQEX_JOIN_ANTI);
    const bool use_probe_fmask = !use_spec && !is_mark && probe_src.has_filter_bitmask;
    if (probe_src.has_filter_bitmask && !use_probe_fmask) {
        throw InternalException("ExecuteJoinOnTables received an unsupported probe filter bitmask");
    }
    const bool has_probe_late_ov =
        (late_override != nullptr) &&
        (flipped_sides ? (late_override->orig_rhs != nullptr && late_override->d_rhs_orig_ids != nullptr)
                       : (late_override->orig_lhs != nullptr && late_override->d_lhs_orig_ids != nullptr));
    // Core pure-equi/inline-residual SEMI/ANTI emits a compact 1-bit/row filter_bitmask
    // directly over zero-copy StoreRef probe columns (12.5 MB for 100M rows!).
    const bool use_bitmask_out =
        !use_spec && is_semi_anti && !has_probe_late_ov && !post_filter_residual;

    TqexJoinPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.join_kind = static_cast<int32_t>(join_kind);
    plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.is_not_distinct_from_mask = ndf_mask;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.residual_expr_or_null = has_inline_residual ? &residual_prog : nullptr;
    plan.bloom_pushdown_or_null = active_bloom;
    if (use_probe_fmask) {
        plan.plan_flags |= TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    }
    if (use_bitmask_out) {
        plan.plan_flags |= TQEX_JOIN_PLAN_FLAG_BITMASK_OUT;
    }

    // Allocate output buffers with automatic resize on TQEX_JOIN_ERR_BUFFER_TOO_SMALL.
    const bool probe_only = is_semi_anti &&
                            (!use_spec || (num_equi > 0u &&
                                           (variant_hint == TQEX_JOIN_VARIANT_AUTO ||
                                            variant_hint == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM)));
    const uint64_t probe_rows = probe_src.row_count, build_rows = build_src.row_count;
    if (probe_rows > INT32_MAX || build_rows > INT32_MAX)
        throw NotImplementedException("Join input exceeds signed row-id capacity");
    const uint64_t eff_probe_rows =
        (probe_src.has_filter_bitmask && probe_src.has_filter_surviving_count)
            ? std::min<uint64_t>(probe_rows, probe_src.filter_surviving_count)
            : probe_rows;
    uint64_t cap_pairs = use_bitmask_out ? 0ULL : eff_probe_rows;
    if (!use_bitmask_out && !is_mark && !is_semi_anti && join_kind != TQEX_JOIN_SINGLE) {
        const uint64_t base_rows = std::max(eff_probe_rows, build_rows);
        const bool is_outer = (join_kind == TQEX_JOIN_LEFT || join_kind == TQEX_JOIN_RIGHT ||
                               join_kind == TQEX_JOIN_FULL);
        const uint64_t headroom =
            (base_rows >= 33554432ULL) ? (is_outer ? (base_rows >> 3u) : (base_rows >> 4u))
                                       : 16777216ULL;
        cap_pairs = std::max<uint64_t>(
            64ULL, std::min<uint64_t>(2ULL * base_rows, base_rows + headroom));
    }

    TcrDeviceBuffer d_probe_ids;
    TcrDeviceBuffer d_build_ids;
    TcrDeviceBuffer d_mark_vals;
    TcrDeviceBuffer d_mark_valid;
    TcrDeviceBuffer d_semi_bitmask;
    if (use_bitmask_out && probe_rows > 0ULL) {
        if (use_probe_fmask) {
            // Clone input probe filter_bitmask so Core intersects in-place without mutating shared owner.
            d_semi_bitmask = IntersectBitmasksOnGpu(
                probe_src.filter_bitmask, probe_src.filter_bitmask, probe_rows, state.device_id);
        } else {
            d_semi_bitmask.Allocate(BitmaskWordCount(probe_rows) * sizeof(uint64_t), state.device_id);
        }
    }

    TqexJoinResultDesc res;
    std::memset(&res, 0, sizeof(res));

    for (int attempt = 0; attempt < 8; ++attempt) {
        std::memset(&res, 0, sizeof(res));
        res.capacity_pairs = cap_pairs;
        if (is_mark) {
            if (probe_src.row_count > 0ULL) {
                d_mark_vals.Allocate(probe_src.row_count, state.device_id);
                d_mark_valid.Allocate(BitmaskWordCount(probe_src.row_count) * sizeof(uint64_t),
                                      state.device_id);
                res.d_mark_values_out = d_mark_vals.As<uint8_t>();
                res.d_mark_valid_bits_out = d_mark_valid.As<uint64_t>();
            }
        } else if (use_bitmask_out) {
            if (probe_rows > 0ULL) {
                res.d_mark_valid_bits_out = d_semi_bitmask.As<uint64_t>();
            }
        } else {
            if (use_probe_fmask && probe_rows > 0ULL) {
                res.d_mark_valid_bits_out =
                    const_cast<uint64_t *>(probe_src.filter_bitmask.As<uint64_t>());
            }
            if (cap_pairs > 0ULL) {
                d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
                res.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
                if (!probe_only) {
                    d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
                    res.d_build_row_ids_out = d_build_ids.As<int32_t>();
                }
            }
        }

        const int32_t rc =
            use_spec ? api.hash_join_v2_spec_eval(&build_desc, &probe_desc, &plan, &res,
                                                  state.device_id)
                     : api.hash_join_v2_core_eval(&build_desc, &probe_desc, &plan, &res,
                                                  state.device_id);
        if (rc == TQEX_JOIN_ERR_BUFFER_TOO_SMALL) {
            const uint64_t next_cap = res.out_match_count;
            if (next_cap > std::numeric_limits<uint64_t>::max() / sizeof(int32_t)) ThrowOnJoinV2Status(rc);
            if (next_cap <= cap_pairs || attempt == 7) {
                ThrowOnJoinV2Status(rc);
            }
            cap_pairs = next_cap;
            continue;
        }
        if (rc != TQEX_JOIN_OK) {
            ThrowOnJoinV2Status(rc);
        }
        break;
    }

    RecordExecutedJoinVariant(state, res.executed_variant);
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_n = res.out_match_count;

    // 1. MARK join output: [projected LHS cols..., mark_bool_col].
    if (is_mark) {
        TcrDeviceTable out;
        out.row_count = lhs_table.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out);

        TcrDeviceColumn mark_col;
        mark_col.logical_type = LogicalType::BOOLEAN;
        mark_col.dtype = TQEX_TCR_BOOL;
        mark_col.row_count = lhs_table.row_count;
        mark_col.has_nulls = (lhs_table.row_count > 0ULL);
        mark_col.device_id = state.device_id;
        mark_col.data = std::move(d_mark_vals);
        mark_col.valid_bits = std::move(d_mark_valid);
        out.columns.push_back(std::move(mark_col));
        return out;
    }

    // 2. SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI output: ONLY surviving probe side!
    if (is_semi_anti) {
        if (use_bitmask_out) {
            if (out_n == 0ULL) {
                return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                                 state.device_id);
            }
            TcrDeviceTable out;
            out.row_count = probe_src.row_count;
            out.device_id = state.device_id;
            out.bindings = node.output_bindings;
            AppendProjectedClonedCols(
                probe_src, flipped_sides ? node.right_projection_map : node.left_projection_map,
                state.device_id, out);
            if (out_n < probe_src.row_count) {
                out.has_filter_bitmask = true;
                out.filter_bitmask = std::move(d_semi_bitmask);
                out.has_filter_surviving_count = true;
                out.filter_surviving_count = out_n;
            }
            return out;
        }
        TcrDeviceTable out;
        out.row_count = out_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        if (flipped_sides) {
            if (late_override != nullptr && late_override->orig_rhs != nullptr &&
                late_override->d_rhs_orig_ids != nullptr) {
                TcrDeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
                    state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows,
                    d_probe_ids.As<int32_t>(), out_n, false);
                AppendProjectedGatheredCols(*late_override->orig_rhs, node.right_projection_map,
                                            d_mapped.As<int32_t>(), out_n, false, state.device_id,
                                            out);
            } else {
                AppendProjectedGatheredCols(rhs_table, node.right_projection_map,
                                            d_probe_ids.As<int32_t>(), out_n, false,
                                            state.device_id, out);
            }
        } else {
            if (late_override != nullptr && late_override->orig_lhs != nullptr &&
                late_override->d_lhs_orig_ids != nullptr) {
                TcrDeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
                    state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows,
                    d_probe_ids.As<int32_t>(), out_n, false);
                AppendProjectedGatheredCols(*late_override->orig_lhs, node.left_projection_map,
                                            d_mapped.As<int32_t>(), out_n, false, state.device_id,
                                            out);
            } else {
                AppendProjectedGatheredCols(lhs_table, node.left_projection_map,
                                            d_probe_ids.As<int32_t>(), out_n, false,
                                            state.device_id, out);
            }
        }
        return out;
    }

    // 3. INNER / LEFT / RIGHT / FULL / SINGLE output: [projected LHS..., projected RHS...].
    const int32_t *d_lhs_ids = swapped ? d_build_ids.As<int32_t>() : d_probe_ids.As<int32_t>();
    const int32_t *d_rhs_ids = swapped ? d_probe_ids.As<int32_t>() : d_build_ids.As<int32_t>();
    const bool lhs_nullable = (join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TQEX_JOIN_LEFT || join_kind == TQEX_JOIN_FULL ||
                               join_kind == TQEX_JOIN_SINGLE);

    const TcrDeviceTable *eff_lhs_tbl = &lhs_table;
    const TcrDeviceTable *eff_rhs_tbl = &rhs_table;
    TcrDeviceBuffer d_mapped_lhs_buf, d_mapped_rhs_buf;
    const int32_t *eff_lhs_ids = d_lhs_ids;
    const int32_t *eff_rhs_ids = d_rhs_ids;
    if (late_override != nullptr && late_override->orig_lhs != nullptr &&
        late_override->d_lhs_orig_ids != nullptr) {
        eff_lhs_tbl = late_override->orig_lhs;
        if (!(late_override->lhs_compacted_rows == 0ULL && lhs_nullable)) {
            d_mapped_lhs_buf = MapCompactedJoinRowIdsOnGpu(
                state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows,
                d_lhs_ids, out_n, lhs_nullable);
            eff_lhs_ids = d_mapped_lhs_buf.As<int32_t>();
        }
    }
    if (late_override != nullptr && late_override->orig_rhs != nullptr &&
        late_override->d_rhs_orig_ids != nullptr) {
        eff_rhs_tbl = late_override->orig_rhs;
        if (!(late_override->rhs_compacted_rows == 0ULL && rhs_nullable)) {
            d_mapped_rhs_buf = MapCompactedJoinRowIdsOnGpu(
                state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows,
                d_rhs_ids, out_n, rhs_nullable);
            eff_rhs_ids = d_mapped_rhs_buf.As<int32_t>();
        }
    }

    if (post_filter_residual && out_n > 0ULL) {
        // Late-gather ONLY columns referenced by join_predicate (never wide unreferenced
        // payload columns!), filter, remap row IDs, then gather projected outputs for final_n!
        std::unordered_set<uint64_t> pred_used;
        const bool have_pred_binds = CollectJoinColRefBindings(*node.join_predicate, pred_used);

        TcrDeviceTable combined_pred;
        combined_pred.row_count = out_n;
        combined_pred.device_id = state.device_id;
        for (size_t c = 0u; c < eff_lhs_tbl->columns.size(); ++c) {
            if (!have_pred_binds ||
                (c < eff_lhs_tbl->bindings.size() &&
                 pred_used.count(PackBindingKeyB(eff_lhs_tbl->bindings[c])))) {
                combined_pred.bindings.push_back(eff_lhs_tbl->bindings[c]);
                combined_pred.columns.push_back(GatherTcrColumn(
                    eff_lhs_tbl->columns[c], eff_lhs_ids, out_n, false, state.device_id));
            }
        }
        for (size_t c = 0u; c < eff_rhs_tbl->columns.size(); ++c) {
            if (!have_pred_binds ||
                (c < eff_rhs_tbl->bindings.size() &&
                 pred_used.count(PackBindingKeyB(eff_rhs_tbl->bindings[c])))) {
                combined_pred.bindings.push_back(eff_rhs_tbl->bindings[c]);
                combined_pred.columns.push_back(GatherTcrColumn(
                    eff_rhs_tbl->columns[c], eff_rhs_ids, out_n, false, state.device_id));
            }
        }

        TcrDeviceColumn pred = EvaluateExprOnGpu(state, combined_pred, *node.join_predicate,
                                                 ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.IsStoreRef()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        TcrDeviceBuffer d_sel_ids(out_n * sizeof(uint32_t), state.device_id);
        uint64_t final_n = 0ULL;
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                           out_n, d_sel_ids.As<uint32_t>(), &final_n,
                                           state.device_id),
                       "ExecuteJoinNode:post_filter_select_nonzero");
        state.RecordKernelLaunch(1ULL);

        if (final_n == 0ULL) {
            return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                             state.device_id);
        }

        // Remap surviving match IDs through d_sel_ids and gather projected payload columns ONLY
        // for the final surviving rows!
        TcrDeviceBuffer d_final_lhs(final_n * sizeof(int32_t), state.device_id);
        TcrDeviceBuffer d_final_rhs(final_n * sizeof(int32_t), state.device_id);
        TqexTcrColumnView sv_l, dv_l, sv_r, dv_r;
        std::memset(&sv_l, 0, sizeof(sv_l));
        std::memset(&dv_l, 0, sizeof(dv_l));
        std::memset(&sv_r, 0, sizeof(sv_r));
        std::memset(&dv_r, 0, sizeof(dv_r));
        sv_l.data = const_cast<void*>(static_cast<const void*>(eff_lhs_ids)); sv_l.row_count = out_n; sv_l.dtype = TQEX_TCR_I32; sv_l.storage_kind = TQEX_TCR_STORAGE_FLAT;
        dv_l.data = d_final_lhs.Data(); dv_l.row_count = final_n; dv_l.dtype = TQEX_TCR_I32; dv_l.storage_kind = TQEX_TCR_STORAGE_FLAT;
        sv_r.data = const_cast<void*>(static_cast<const void*>(eff_rhs_ids)); sv_r.row_count = out_n; sv_r.dtype = TQEX_TCR_I32; sv_r.storage_kind = TQEX_TCR_STORAGE_FLAT;
        dv_r.data = d_final_rhs.Data(); dv_r.row_count = final_n; dv_r.dtype = TQEX_TCR_I32; dv_r.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(papi.gather(&sv_l, d_sel_ids.As<int32_t>(), final_n, 0u, &dv_l, state.device_id),
                       "ExecuteJoinNode:post_filter_remap_lhs");
        CheckTcrStatus(papi.gather(&sv_r, d_sel_ids.As<int32_t>(), final_n, 0u, &dv_r, state.device_id),
                       "ExecuteJoinNode:post_filter_remap_rhs");
        state.RecordKernelLaunch(2ULL);

        TcrDeviceTable late_out;
        if (TryCaptureJoinLateMatOutput(node, *eff_lhs_tbl, *eff_rhs_tbl, d_final_lhs,
                                        d_final_lhs.As<int32_t>(), d_final_rhs,
                                        d_final_rhs.As<int32_t>(), final_n, false, false,
                                        state.device_id, late_out)) {
            return late_out;
        }

        TcrDeviceTable out;
        out.row_count = final_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedGatheredCols(*eff_lhs_tbl, node.left_projection_map,
                                    d_final_lhs.As<int32_t>(), final_n, false, state.device_id, out);
        AppendProjectedGatheredCols(*eff_rhs_tbl, node.right_projection_map,
                                    d_final_rhs.As<int32_t>(), final_n, false, state.device_id, out);
        return out;
    }

    {
        const TcrDeviceBuffer &lhs_buf_owner =
            (!d_mapped_lhs_buf.Empty()) ? d_mapped_lhs_buf : (swapped ? d_build_ids : d_probe_ids);
        const TcrDeviceBuffer &rhs_buf_owner =
            (!d_mapped_rhs_buf.Empty()) ? d_mapped_rhs_buf : (swapped ? d_probe_ids : d_build_ids);
        TcrDeviceTable late_out;
        if (TryCaptureJoinLateMatOutput(node, *eff_lhs_tbl, *eff_rhs_tbl, lhs_buf_owner,
                                        eff_lhs_ids, rhs_buf_owner, eff_rhs_ids, out_n,
                                        lhs_nullable, rhs_nullable, state.device_id, late_out)) {
            return late_out;
        }
    }

    TcrDeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    AppendProjectedGatheredCols(*eff_lhs_tbl, node.left_projection_map, eff_lhs_ids, out_n,
                                lhs_nullable, state.device_id, out);
    AppendProjectedGatheredCols(*eff_rhs_tbl, node.right_projection_map, eff_rhs_ids, out_n,
                                rhs_nullable, state.device_id, out);
    return out;
}

namespace {

enum : uint64_t { kRowIdPointLookupMaxBuildRows = 65536ULL };

struct RowIdProbeCandidate {
    size_t probe_side;
    size_t build_side;
    size_t cond_idx;
    const TcrExecNode *proj_node;
    const TcrExecNode *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    std::vector<uint32_t> scan_col_indices;

    RowIdProbeCandidate()
        : probe_side(0u),
          build_side(1u),
          cond_idx(0u),
          proj_node(nullptr),
          scan_node(nullptr) {}
};

std::shared_ptr<TzdbTableHandle> TryResolveTzdbHandleForScan(TcrExecRuntimeState &state,
                                                             const TcrExecNode &scan_node) {
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (tz) {
        return tz;
    }
    if (scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
            std::shared_ptr<TzdbTableHandle> companion =
                FindTzdbForDuckTable(state.exec_ctx.client, dt);
            if (companion &&
                static_cast<uint64_t>(dt.GetStorage().GetTotalRows()) == companion->total_rows()) {
                return companion;
            }
        }
    }
    return std::shared_ptr<TzdbTableHandle>();
}

bool TryMatchRowIdProbeSide(TcrExecRuntimeState &state, const TcrExecNode &join_node,
                            size_t probe_side, RowIdProbeCandidate &out_cand) {
    if (probe_side >= join_node.children.size() || !join_node.children[probe_side]) {
        return false;
    }
    const TcrExecNode *probe_root = join_node.children[probe_side].get();
    const TcrExecNode *proj_node = nullptr;
    const TcrExecNode *scan_node = probe_root;
    if (probe_root->kind == TcrExecNodeKind::PROJECTION) {
        if (probe_root->children.size() != 1u || !probe_root->children[0]) {
            return false;
        }
        if (probe_root->expressions.size() != probe_root->output_bindings.size() ||
            probe_root->expressions.size() != probe_root->output_types.size()) {
            return false;
        }
        for (size_t i = 0; i < probe_root->expressions.size(); ++i) {
            if (!probe_root->expressions[i] || probe_root->expressions[i]->IsVolatile() ||
                ExprContainsErrorFunction(*probe_root->expressions[i])) {
                return false;
            }
        }
        proj_node = probe_root;
        scan_node = probe_root->children[0].get();
    }
    if (!scan_node || scan_node->kind != TcrExecNodeKind::SEQ_SCAN) {
        return false;
    }
    if (!scan_node->table_function.projection_pushdown) {
        return false;
    }
    if ((scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty()) {
        return false;
    }
    if (scan_node->column_ids.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = TryResolveTzdbHandleForScan(state, *scan_node);
    if (!tz) {
        return false;
    }

    const bool use_proj_ids = !scan_node->projection_ids.empty();
    const size_t scan_out_cols =
        use_proj_ids ? scan_node->projection_ids.size() : scan_node->column_ids.size();
    if (scan_out_cols == 0u || scan_node->output_bindings.size() != scan_out_cols ||
        scan_node->output_types.size() != scan_out_cols) {
        return false;
    }

    std::vector<uint32_t> scan_col_indices;
    scan_col_indices.reserve(scan_out_cols);
    std::vector<ColumnBinding> scan_rowid_bindings;
    std::vector<idx_t> scan_rowid_slots;

    for (size_t i = 0; i < scan_out_cols; ++i) {
        const idx_t rel_idx =
            use_proj_ids ? scan_node->projection_ids[i] : static_cast<idx_t>(i);
        if (rel_idx >= scan_node->column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan_node->column_ids[rel_idx];
        if (!ci.GetChildIndexes().empty()) {
            return false;
        }
        TqexTcrDType bridge_dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(scan_node->output_types[i], bridge_dt)) {
            return false;
        }
        if (ci.IsRowIdColumn()) {
            if (scan_node->output_types[i].id() != LogicalTypeId::BIGINT &&
                scan_node->output_types[i].id() != LogicalTypeId::UBIGINT) {
                return false;
            }
            scan_col_indices.push_back(TzdbTableHandle::kRowIdColSentinel);
            scan_rowid_bindings.push_back(scan_node->output_bindings[i]);
            scan_rowid_slots.push_back(static_cast<idx_t>(i));
        } else if (ci.IsEmptyColumn()) {
            scan_col_indices.push_back(TzdbTableHandle::kEmptyColSentinel);
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else {
            const idx_t primary_idx = ci.GetPrimaryIndex();
            if (primary_idx >= tz->num_cols()) {
                return false;
            }
            const uint32_t cidx = static_cast<uint32_t>(primary_idx);
            if (scan_node->output_types[i].InternalType() !=
                tz->duckdb_types()[cidx].InternalType()) {
                return false;
            }
            scan_col_indices.push_back(cidx);
        }
    }
    if (scan_rowid_bindings.empty()) {
        return false;
    }

    std::vector<ColumnBinding> probe_rowid_bindings;
    std::vector<idx_t> probe_rowid_slots;
    if (proj_node != nullptr) {
        for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
            const Expression &pe = *proj_node->expressions[i];
            bool is_rowid_passthrough = false;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const ColumnBinding &b = pe.Cast<BoundColumnRefExpression>().binding;
                for (size_t r = 0; r < scan_rowid_bindings.size(); ++r) {
                    if (scan_rowid_bindings[r] == b) {
                        is_rowid_passthrough = true;
                        break;
                    }
                }
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t slot = pe.Cast<BoundReferenceExpression>().index;
                for (size_t r = 0; r < scan_rowid_slots.size(); ++r) {
                    if (scan_rowid_slots[r] == slot) {
                        is_rowid_passthrough = true;
                        break;
                    }
                }
            }
            if (is_rowid_passthrough) {
                probe_rowid_bindings.push_back(proj_node->output_bindings[i]);
                probe_rowid_slots.push_back(static_cast<idx_t>(i));
            }
        }
        if (probe_rowid_bindings.empty()) {
            return false;
        }
    } else {
        probe_rowid_bindings = scan_rowid_bindings;
        probe_rowid_slots = scan_rowid_slots;
    }

    for (size_t k = 0; k < join_node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (cond.comparison != ExpressionType::COMPARE_EQUAL || !cond.left || !cond.right) {
            continue;
        }
        const Expression &probe_expr = (probe_side == 0u) ? *cond.left : *cond.right;
        bool matches_rowid = false;
        if (probe_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const ColumnBinding &b = probe_expr.Cast<BoundColumnRefExpression>().binding;
            for (size_t r = 0; r < probe_rowid_bindings.size(); ++r) {
                if (probe_rowid_bindings[r] == b) {
                    matches_rowid = true;
                    break;
                }
            }
        } else if (probe_expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t slot = probe_expr.Cast<BoundReferenceExpression>().index;
            for (size_t r = 0; r < probe_rowid_slots.size(); ++r) {
                if (probe_rowid_slots[r] == slot) {
                    matches_rowid = true;
                    break;
                }
            }
        }
        if (matches_rowid) {
            out_cand.probe_side = probe_side;
            out_cand.build_side = 1u - probe_side;
            out_cand.cond_idx = k;
            out_cand.proj_node = proj_node;
            out_cand.scan_node = scan_node;
            out_cand.tz = std::move(tz);
            out_cand.scan_col_indices = std::move(scan_col_indices);
            return true;
        }
    }
    return false;
}

bool TrySelectRowIdProbeCandidate(TcrExecRuntimeState &state, const TcrExecNode &node,
                                  RowIdProbeCandidate &out_cand) {
    if (node.kind != TcrExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        node.join_conditions.empty()) {
        return false;
    }
    if (node.join_type == JoinType::SEMI) {
        if (TryMatchRowIdProbeSide(state, node, 0u, out_cand)) {
            return true;
        }
        return TryMatchRowIdProbeSide(state, node, 1u, out_cand);
    }
    if (node.join_type == JoinType::RIGHT_SEMI) {
        if (TryMatchRowIdProbeSide(state, node, 1u, out_cand)) {
            return true;
        }
        return TryMatchRowIdProbeSide(state, node, 0u, out_cand);
    }
    if (node.join_type == JoinType::INNER) {
        RowIdProbeCandidate c0;
        RowIdProbeCandidate c1;
        const bool m0 = TryMatchRowIdProbeSide(state, node, 0u, c0);
        const bool m1 = TryMatchRowIdProbeSide(state, node, 1u, c1);
        if (m0 && !m1) {
            out_cand = std::move(c0);
            return true;
        }
        if (m1 && !m0) {
            out_cand = std::move(c1);
            return true;
        }
        if (m0 && m1) {
            if (c1.tz->total_rows() > c0.tz->total_rows() ||
                (c1.tz->total_rows() == c0.tz->total_rows() &&
                 c1.scan_col_indices.size() > c0.scan_col_indices.size())) {
                out_cand = std::move(c1);
            } else {
                out_cand = std::move(c0);
            }
            return true;
        }
    }
    return false;
}

bool TryExtractUniqueBuildRowIds(TcrExecRuntimeState &state, const TcrDeviceTable &build_table,
                                 const Expression &build_expr, uint64_t total_rows,
                                 std::vector<uint64_t> &unique_rids_out) {
    unique_rids_out.clear();
    if (build_table.row_count == 0ULL) {
        return true;
    }
    CheckNonBinaryCollationOrThrow(build_expr);
    TcrDeviceColumn key_col =
        EvaluateExprOnGpu(state, build_table, build_expr, ExprLoweringSite::JOIN_RESIDUAL);
    if (key_col.row_count != build_table.row_count) {
        return false;
    }

    const LogicalTypeId tid = key_col.logical_type.id();
    if (tid == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
        tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::UTINYINT ||
        tid == LogicalTypeId::USMALLINT || tid == LogicalTypeId::UINTEGER) {
        key_col = CastColumnOnGpu(state, key_col, LogicalType::BIGINT);
    } else if (tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) {
        return false;
    }

    if (key_col.dtype != TQEX_TCR_I64 && key_col.dtype != TQEX_TCR_U64) {
        return false;
    }
    if (key_col.IsStoreRef()) {
        EnsureFlatOnGpu(key_col, state.device_id);
    }

    const uint64_t n = key_col.row_count;
    std::vector<uint64_t> h_valid;
    const bool check_valid = !key_col.valid_bits.Empty();
    if (check_valid) {
        const uint64_t vwords = BitmaskWordCount(n);
        h_valid.resize(static_cast<size_t>(vwords), 0ULL);
        key_col.valid_bits.CopyToHost(h_valid.data(), vwords * sizeof(uint64_t));
    }
    auto is_row_valid = [&](uint64_t i) -> bool {
        if (!check_valid) {
            return true;
        }
        return ((h_valid[static_cast<size_t>(i >> 6u)] >> (i & 63ULL)) & 1ULL) != 0ULL;
    };

    unique_rids_out.reserve(static_cast<size_t>(n));
    if (key_col.dtype == TQEX_TCR_U64) {
        std::vector<uint64_t> h_vals(static_cast<size_t>(n), 0ULL);
        key_col.data.CopyToHost(h_vals.data(), n * sizeof(uint64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (!is_row_valid(i)) {
                continue;
            }
            const uint64_t rid = h_vals[static_cast<size_t>(i)];
            if (rid < total_rows) {
                unique_rids_out.push_back(rid);
            }
        }
    } else {
        std::vector<int64_t> h_vals(static_cast<size_t>(n), 0LL);
        key_col.data.CopyToHost(h_vals.data(), n * sizeof(int64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (!is_row_valid(i)) {
                continue;
            }
            const int64_t rid = h_vals[static_cast<size_t>(i)];
            if (rid >= 0LL && static_cast<uint64_t>(rid) < total_rows) {
                unique_rids_out.push_back(static_cast<uint64_t>(rid));
            }
        }
    }

    if (unique_rids_out.size() > 1u) {
        std::sort(unique_rids_out.begin(), unique_rids_out.end());
        unique_rids_out.erase(std::unique(unique_rids_out.begin(), unique_rids_out.end()),
                              unique_rids_out.end());
    }
    return true;
}

} // namespace

// ============================================================================
// Join, Correlated DelimJoin / DelimGet, Materialized CTE / CTERef
// ============================================================================

TcrDeviceTable ExecuteJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    // F13: Fold 0/1-row scalar subquery RHS directly into GPU filters / constant broadcasts
    // (and enforce DuckDB's `> 1 row` InvalidInputException even when the probe side is empty).
    if (node.has_scalar_subquery_rhs) {
        TcrDeviceTable sq_out;
        if (TryExecuteScalarSubqueryJoinRhs(state, node, sq_out)) {
            return sq_out;
        }
    }

    RowIdProbeCandidate cand;
    if (TrySelectRowIdProbeCandidate(state, node, cand)) {
        // Evaluate the build side first: when it returns <= 65536 rows (e.g. DuckDB's
        // LateMaterialization TOP_N/LIMIT SEMI join or selective INNER join on rowid), point-fetch
        // ONLY the matching row IDs from `.tzdb` and feed the tiny probe subset into the existing
        // GPU join executor for 100% exact semantics (including extra conditions & predicates).
        TcrDeviceTable build_table = ExecuteTcrExecNode(state, *node.children[cand.build_side]);
        EnsureHostTableUploadedToGpu(state, build_table);
        EnsureCompactedOnGpu(build_table, state.device_id);

        auto finish_join = [&](TcrDeviceTable &probe_table) -> TcrDeviceTable {
            if (cand.probe_side == 0u) {
                return ExecuteJoinOnTables(state, node, probe_table, build_table);
            }
            return ExecuteJoinOnTables(state, node, build_table, probe_table);
        };

        if (build_table.row_count == 0ULL) {
            SetStorageBackend("tzdb");
            SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
            if (state.forced_variant.empty()) {
                return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                                 state.device_id);
            }
            const TcrExecNode &probe_root = *node.children[cand.probe_side];
            TcrDeviceTable empty_probe = MakeEmptyTableFromSchemaB(
                probe_root.output_types, probe_root.output_bindings, state.device_id);
            return finish_join(empty_probe);
        }

        if (build_table.row_count <= kRowIdPointLookupMaxBuildRows) {
            const TcrExecJoinCondSpec &cond = node.join_conditions[cand.cond_idx];
            const Expression &build_expr = (cand.probe_side == 0u) ? *cond.right : *cond.left;
            std::vector<uint64_t> unique_rids;
            if (TryExtractUniqueBuildRowIds(state, build_table, build_expr, cand.tz->total_rows(),
                                            unique_rids)) {
                if (unique_rids.empty()) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
                    if (state.forced_variant.empty()) {
                        return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                                         state.device_id);
                    }
                    const TcrExecNode &probe_root = *node.children[cand.probe_side];
                    TcrDeviceTable empty_probe = MakeEmptyTableFromSchemaB(
                        probe_root.output_types, probe_root.output_bindings, state.device_id);
                    return finish_join(empty_probe);
                }

                shared_ptr<ColumnDataCollection> probe_coll =
                    make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                          cand.scan_node->output_types);
                std::string read_err;
                if (cand.tz->ReadRowsByRowIds(cand.scan_col_indices, cand.scan_node->output_types,
                                              unique_rids, *probe_coll, read_err) &&
                    static_cast<uint64_t>(probe_coll->Count()) ==
                        static_cast<uint64_t>(unique_rids.size())) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));

                    // Zero-GPU-roundtrip host-direct fast path for tiny RowID SEMI/RIGHT_SEMI
                    // point-lookup joins: keep wide tiny results (<= 4096 rows) on host so
                    // downstream projections / tiny sorts / root output avoid hundreds of
                    // synchronous per-column H2D + D2H CUDA transfers.
                    const bool is_probe_semi =
                        (node.join_type == JoinType::SEMI && cand.probe_side == 0u) ||
                        (node.join_type == JoinType::RIGHT_SEMI && cand.probe_side == 1u);
                    if (is_probe_semi && unique_rids.size() <= 4096ULL &&
                        node.join_conditions.size() == 1u && !node.join_predicate &&
                        state.forced_variant.empty()) {
                        CheckNonBinaryCollationOrThrow(*cond.left);
                        CheckNonBinaryCollationOrThrow(*cond.right);
                        shared_ptr<ColumnDataCollection> cur_coll = probe_coll;
                        bool host_ok = true;
                        if (cand.proj_node != nullptr) {
                            shared_ptr<ColumnDataCollection> proj_coll =
                                make_shared_ptr<ColumnDataCollection>(
                                    state.exec_ctx.client, cand.proj_node->output_types);
                            if (TryExecuteHostProjectionOnCollection(
                                    state, *cand.proj_node, *cur_coll,
                                    cand.scan_node->output_bindings, *proj_coll)) {
                                cur_coll = proj_coll;
                            } else {
                                host_ok = false;
                            }
                        }
                        if (host_ok) {
                            const vector<idx_t> &pmap = (cand.probe_side == 0u)
                                                            ? node.left_projection_map
                                                            : node.right_projection_map;
                            shared_ptr<ColumnDataCollection> out_coll =
                                TryProjectHostCollectionByMap(state.exec_ctx.client, cur_coll,
                                                              pmap, node.output_types);
                            if (out_coll &&
                                out_coll->ColumnCount() == node.output_bindings.size()) {
                                return MakeHostBackedTcrTable(state, out_coll,
                                                              node.output_bindings);
                            }
                        }
                    }

                    TcrDeviceTable probe_table = UploadCollectionToTcrTable(
                        *probe_coll, cand.scan_node->output_bindings, state.device_id);
                    if (cand.proj_node != nullptr) {
                        TcrDeviceTable proj_table;
                        proj_table.row_count = probe_table.row_count;
                        proj_table.device_id = state.device_id;
                        proj_table.bindings = cand.proj_node->output_bindings;
                        proj_table.columns.reserve(cand.proj_node->expressions.size());
                        for (size_t i = 0; i < cand.proj_node->expressions.size(); ++i) {
                            proj_table.columns.push_back(EvaluateExprOnGpu(
                                state, probe_table, *cand.proj_node->expressions[i],
                                ExprLoweringSite::PROJECTION));
                        }
                        probe_table = std::move(proj_table);
                    }
                    return finish_join(probe_table);
                }
            }
        }

        // Fallthrough when build_table exceeds threshold or point-lookup was inapplicable:
        // reuse the already-evaluated build_table so zero work is wasted.
        TcrDeviceTable probe_table = ExecuteTcrExecNode(state, *node.children[cand.probe_side]);
        EnsureHostTableUploadedToGpu(state, probe_table);
        EnsureCompactedOnGpu(probe_table, state.device_id);
        return finish_join(probe_table);
    }

    // F5: Build-side Bloom + Min/Max SIP pushdown (`.tzdb` RG pruning + GPU Bloom bitmask).
    {
        TcrDeviceTable sip_out;
        if (TryExecuteSipHashJoin(state, node, sip_out)) {
            return sip_out;
        }
    }

    // Intra-query Scan/Filter CSE for self-joins & repeated identical scan+filter subplans.
    TcrDeviceTable lhs;
    TcrDeviceTable rhs;
    if (!TryExecuteIdenticalScanFilterPair(state, *node.children[0], *node.children[1], lhs, rhs)) {
        lhs = ExecuteTcrExecNode(state, *node.children[0]);
        rhs = ExecuteTcrExecNode(state, *node.children[1]);
        EnsureHostTableUploadedToGpu(state, lhs);
        EnsureHostTableUploadedToGpu(state, rhs);
    }

    // Determine which side is logical probe vs build to avoid eager compaction on wide tables.
    size_t probe_side = 0u;
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        probe_side = 1u;
    } else if (node.join_type == JoinType::INNER) {
        if (!lhs.has_filter_bitmask && rhs.has_filter_bitmask) {
            probe_side = 1u;
        } else if (lhs.has_filter_bitmask && !rhs.has_filter_bitmask) {
            probe_side = 0u;
        } else if (lhs.row_count < rhs.row_count) {
            probe_side = 1u;
        }
    }
    const size_t build_side = 1u - probe_side;
    const TcrDeviceTable &probe_cand = (probe_side == 0u) ? lhs : rhs;
    const TcrDeviceTable &build_cand = (build_side == 0u) ? lhs : rhs;
    const bool sparse_masked_probe =
        probe_cand.has_filter_bitmask &&
        ((probe_cand.has_filter_surviving_count &&
          probe_cand.filter_surviving_count * 4ULL < probe_cand.row_count) ||
         build_cand.row_count >= 2000000ULL);
    const bool direct_probe_mask =
        CanDirectCoreProbeFilterMask(node, probe_side, state.forced_variant) &&
        !sparse_masked_probe;

    TcrDeviceTable thin_lhs, thin_rhs;
    TcrDeviceBuffer d_lhs_orig_ids, d_rhs_orig_ids;
    uint64_t lhs_surv = 0ULL, rhs_surv = 0ULL;
    bool use_thin_lhs = false, use_thin_rhs = false;
    LateProbePayloadOverride ov;
    bool have_ov = false;

    const bool lhs_emits_payloads =
        (node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::RIGHT_ANTI);
    const bool rhs_emits_payloads =
        (node.join_type != JoinType::SEMI && node.join_type != JoinType::ANTI &&
         node.join_type != JoinType::MARK);

    // Prepare LHS: leave uncompacted if it's the direct-mask Core probe side; otherwise
    // late-compact ONLY referenced key/residual columns (except MARK LHS which clones all cols).
    if (lhs.has_filter_bitmask) {
        const bool keep_lhs_mask = (probe_side == 0u && direct_probe_mask);
        if (!keep_lhs_mask) {
            if (node.join_type != JoinType::MARK &&
                TryLateCompactMaskedJoinSide(state, node, 0u, lhs, thin_lhs, d_lhs_orig_ids,
                                             lhs_surv)) {
                use_thin_lhs = true;
                if (lhs_emits_payloads) {
                    ov.orig_lhs = &lhs;
                    ov.d_lhs_orig_ids = &d_lhs_orig_ids;
                    ov.lhs_compacted_rows = lhs_surv;
                    have_ov = true;
                }
            } else {
                EnsureCompactedOnGpu(lhs, state.device_id);
            }
        }
    }

    // Prepare RHS: leave uncompacted if it's the direct-mask Core probe side; otherwise
    // late-compact ONLY referenced key/residual columns (never compacting wide dead payloads!).
    if (rhs.has_filter_bitmask) {
        const bool keep_rhs_mask = (probe_side == 1u && direct_probe_mask);
        if (!keep_rhs_mask) {
            if (TryLateCompactMaskedJoinSide(state, node, 1u, rhs, thin_rhs, d_rhs_orig_ids,
                                             rhs_surv)) {
                use_thin_rhs = true;
                if (rhs_emits_payloads) {
                    ov.orig_rhs = &rhs;
                    ov.d_rhs_orig_ids = &d_rhs_orig_ids;
                    ov.rhs_compacted_rows = rhs_surv;
                    have_ov = true;
                }
            } else {
                EnsureCompactedOnGpu(rhs, state.device_id);
            }
        }
    }
    (void)build_side;

    return ExecuteJoinOnTables(state, node, use_thin_lhs ? thin_lhs : lhs,
                               use_thin_rhs ? thin_rhs : rhs, have_ov ? &ov : nullptr);
}

TcrDeviceTable ExecuteDelimJoinNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    const size_t producer_idx = node.delim_flipped ? 1u : 0u;
    const size_t consumer_idx = node.delim_flipped ? 0u : 1u;

    // 1. Evaluate the delim-producing child (preserve lazy filter_bitmask when safe!).
    TcrDeviceTable producer_table = ExecuteTcrExecNode(state, *node.children[producer_idx]);
    EnsureHostTableUploadedToGpu(state, producer_table);

    bool delim_exprs_direct = true;
    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        if (!node.duplicate_eliminated_columns[i]) {
            delim_exprs_direct = false;
            break;
        }
        const ExpressionClass cls = node.duplicate_eliminated_columns[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
            cls != ExpressionClass::BOUND_CONSTANT) {
            delim_exprs_direct = false;
            break;
        }
    }
    const bool keep_prod_mask =
        producer_table.has_filter_bitmask && delim_exprs_direct &&
        CanDirectCoreProbeFilterMask(node, producer_idx, state.forced_variant);
    if (producer_table.has_filter_bitmask && !keep_prod_mask) {
        EnsureCompactedOnGpu(producer_table, state.device_id);
    }

    // 2. Evaluate duplicate_eliminated_columns on the producer and deduplicate on GPU.
    TcrDeviceTable raw_delim;
    raw_delim.row_count = producer_table.row_count;
    raw_delim.device_id = state.device_id;
    std::vector<idx_t> all_delim_cols;
    raw_delim.columns.reserve(node.duplicate_eliminated_columns.size());
    raw_delim.bindings.reserve(node.duplicate_eliminated_columns.size());
    all_delim_cols.reserve(node.duplicate_eliminated_columns.size());
    for (size_t i = 0; i < node.duplicate_eliminated_columns.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*node.duplicate_eliminated_columns[i]);
        raw_delim.columns.push_back(EvaluateExprOnGpu(
            state, producer_table, *node.duplicate_eliminated_columns[i],
            ExprLoweringSite::GROUP_BY_KEY));
        raw_delim.bindings.push_back(ColumnBinding(0, i));
        all_delim_cols.push_back(static_cast<idx_t>(i));
    }
    if (producer_table.has_filter_bitmask) {
        raw_delim.has_filter_bitmask = true;
        raw_delim.filter_bitmask = producer_table.filter_bitmask.Share();
        raw_delim.has_filter_surviving_count = producer_table.has_filter_surviving_count;
        raw_delim.filter_surviving_count = producer_table.filter_surviving_count;
        EnsureCompactedOnGpu(raw_delim, state.device_id);
    }

    TcrDeviceTable dedup_delim = DeduplicateTableOnGpu(state, raw_delim, all_delim_cols);

    // 3. Push deduplicated delim table onto the execution stack and evaluate consumer child.
    TcrDeviceTable consumer_table;
    {
        ScopedDelimStackGuard guard(state.delim_stack, &dedup_delim);
        consumer_table = ExecuteTcrExecNode(state, *node.children[consumer_idx]);
    }
    EnsureHostTableUploadedToGpu(state, consumer_table);
    EnsureCompactedOnGpu(consumer_table, state.device_id);

    // 4. Short-circuit empty consumer when valid (no forced variant).
    if (consumer_table.row_count == 0ULL && state.forced_variant.empty()) {
        const bool empty_out =
            (node.join_type == JoinType::INNER) ||
            (node.join_type == JoinType::SEMI && !node.delim_flipped) ||
            (node.join_type == JoinType::RIGHT_SEMI && node.delim_flipped);
        if (empty_out) {
            return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings,
                                             state.device_id);
        }
        const bool pass_producer_anti =
            (node.join_type == JoinType::ANTI && !node.delim_flipped) ||
            (node.join_type == JoinType::RIGHT_ANTI && node.delim_flipped);
        if (pass_producer_anti) {
            TcrDeviceTable res;
            res.row_count = producer_table.row_count;
            res.device_id = state.device_id;
            res.bindings = node.output_bindings;
            AppendProjectedClonedCols(
                producer_table,
                node.delim_flipped ? node.right_projection_map : node.left_projection_map,
                state.device_id, res);
            if (producer_table.has_filter_bitmask) {
                res.has_filter_bitmask = true;
                res.filter_bitmask = producer_table.filter_bitmask.Share();
                res.has_filter_surviving_count = producer_table.has_filter_surviving_count;
                res.filter_surviving_count = producer_table.filter_surviving_count;
            }
            return res;
        }
    }

    // 5. Optional L2-bounded SIP Bloom built on consumer_table for large producer_table.
    ScopedSipBloomFilter delim_bloom;
    const TqexJoinBloomFilterHandle *pass_bloom = nullptr;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const bool consumer_is_build =
        (!node.delim_flipped &&
         (node.join_type == JoinType::INNER || node.join_type == JoinType::SEMI ||
          node.join_type == JoinType::ANTI || node.join_type == JoinType::LEFT ||
          node.join_type == JoinType::RIGHT)) ||
        (node.delim_flipped &&
         (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI));
    if (state.forced_variant.empty() && api.HasHashJoinV2() && consumer_is_build &&
        consumer_table.row_count > 4096ULL && producer_table.row_count >= consumer_table.row_count &&
        !node.join_conditions.empty() && node.join_conditions.size() <= TQEX_HASH_JOIN_MAX_KEYS) {
        std::vector<TcrDeviceColumn> bkeys;
        std::vector<TqexTcrColumnView> bviews;
        std::vector<TqexJoinKeySpec> bspecs;
        bool ok_bloom = true;
        for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
            const TcrExecJoinCondSpec &cond = node.join_conditions[k];
            if (!cond.left || !cond.right) { ok_bloom = false; break; }
            if (cond.comparison != ExpressionType::COMPARE_EQUAL &&
                cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                continue;
            }
            if (cond.left->return_type != cond.right->return_type ||
                cond.left->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
                cond.right->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                ok_bloom = false;
                break;
            }
            const Expression &bexpr = (consumer_idx == 0u) ? *cond.left : *cond.right;
            TcrDeviceColumn bk =
                EvaluateExprOnGpu(state, consumer_table, bexpr, ExprLoweringSite::JOIN_RESIDUAL);
            if (JoinNeedsFlatKey(bk, state.device_id, false)) {
                EnsureFlatOnGpu(bk, state.device_id);
            }
            TqexJoinKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.build_col_idx = static_cast<uint32_t>(bviews.size());
            ks.probe_col_idx = ks.build_col_idx;
            ks.is_not_distinct_from =
                (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
            ks.cmp_op = static_cast<uint8_t>(TQEX_JOIN_CMP_EQ);
            bspecs.push_back(ks);
            bviews.push_back(bk.MakeViewAllowIndexed());
            bkeys.push_back(std::move(bk));
        }
        if (ok_bloom && !bspecs.empty()) {
            TqexTcrTableDesc bdesc;
            std::memset(&bdesc, 0, sizeof(bdesc));
            bdesc.num_cols = static_cast<uint32_t>(bviews.size());
            bdesc.row_count = consumer_table.row_count;
            bdesc.cols = &bviews[0];
            const int32_t brc = api.hash_join_v2_build_bloom(
                &bdesc, &bspecs[0], static_cast<uint32_t>(bspecs.size()), &delim_bloom.handle,
                state.device_id);
            if (brc == TQEX_JOIN_OK) {
                delim_bloom.active = true;
                state.RecordKernelLaunch(1ULL);
                if (delim_bloom.handle.bloom_fp_pct <= 50u) {
                    pass_bloom = &delim_bloom.handle;
                }
            }
        }
    }

    // 6. Execute outer join between LHS (child 0) and RHS (child 1).
    if (node.delim_flipped) {
        return ExecuteJoinOnTables(state, node, consumer_table, producer_table, nullptr, pass_bloom,
                                   true);
    }
    return ExecuteJoinOnTables(state, node, producer_table, consumer_table, nullptr, pass_bloom,
                               false);
}

TcrDeviceTable ExecuteDelimGetNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    if (state.delim_stack.empty() || state.delim_stack.back() == nullptr) {
        throw InternalException("DELIM_GET executed without active DELIM_JOIN context");
    }
    const TcrDeviceTable &active_delim = *state.delim_stack.back();
    TcrDeviceTable out = ShareTcrTable(active_delim);
    if (out.columns.size() != node.output_bindings.size()) {
        throw InternalException("DELIM_GET column count mismatch with active delim table");
    }
    for (size_t c = 0; c < out.columns.size() && c < node.output_types.size(); ++c) {
        if (out.columns[c].logical_type != node.output_types[c]) {
            out.columns[c] = CastColumnOnGpu(state, out.columns[c], node.output_types[c]);
        }
    }
    out.bindings = node.output_bindings;
    return out;
}

TcrDeviceTable ExecuteMaterializedCteNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable body = ExecuteTcrExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, body);

    bool had_prev = false;
    TcrDeviceTable prev_entry;
    std::unordered_map<idx_t, TcrDeviceTable>::iterator it = state.cte_tables.find(node.cte_index);
    if (it != state.cte_tables.end()) {
        had_prev = true;
        prev_entry = std::move(it->second);
    }
    state.cte_tables[node.cte_index] = std::move(body);

    try {
        TcrDeviceTable res = ExecuteTcrExecNode(state, *node.children[1]);
        if (had_prev) {
            state.cte_tables[node.cte_index] = std::move(prev_entry);
        } else {
            state.cte_tables.erase(node.cte_index);
        }
        return res;
    } catch (...) {
        if (had_prev) {
            state.cte_tables[node.cte_index] = std::move(prev_entry);
        } else {
            state.cte_tables.erase(node.cte_index);
        }
        throw;
    }
}

TcrDeviceTable ExecuteCteRefNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    std::unordered_map<idx_t, TcrDeviceTable>::const_iterator it =
        state.cte_tables.find(node.cte_index);
    if (it == state.cte_tables.end()) {
        throw InternalException("CTE_REF references unmaterialized CTE index");
    }
    TcrDeviceTable out = ShareTcrTable(it->second);
    out.bindings = node.output_bindings;
    return out;
}

// ============================================================================
// Window Functions (TcrWindow)
// ============================================================================

TcrDeviceTable ExecuteWindowNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    return ExecuteWindowExtNode(state, node);
}

// ============================================================================
// Set Operations (UNION / INTERSECT / EXCEPT [ALL])
// ============================================================================

TcrDeviceTable ExecuteSetOpNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable lhs = ExecuteTcrExecNode(state, *node.children[0]);
    TcrDeviceTable rhs = ExecuteTcrExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);

    const size_t ncols = node.output_types.size();
    if (!ncols || lhs.columns.size() != ncols || rhs.columns.size() != ncols)
        throw InternalException("Set operation input and output widths do not match");

    for (size_t c = 0; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
        if (lhs.columns[c].logical_type != node.output_types[c]) {
            lhs.columns[c] = CastColumnOnGpu(state, lhs.columns[c], node.output_types[c]);
        }
        if (rhs.columns[c].logical_type != node.output_types[c]) {
            rhs.columns[c] = CastColumnOnGpu(state, rhs.columns[c], node.output_types[c]);
        }
    }

    TqexTcrSetOpKind kind = TQEX_SETOP_UNION;
    if (!TryMapSetOpKind(node.original_type, node.setop_all, kind)) {
        throw NotImplementedException("Unsupported SQL set operation kind");
    }

    if (kind == TQEX_SETOP_UNION_ALL && ncols > TQEX_TCR_RA_MAX_KEYS) {
        std::vector<TcrDeviceTable> parts;
        parts.push_back(std::move(lhs));
        parts.push_back(std::move(rhs));
        auto out = ConcatTcrTablesOnGpu(state, parts, node.output_types, node.output_bindings);
        state.RecordVariant("setop.tcr_native_gpu", "tcr_setop");
        return out;
    }
    TqexTcrSetOpSpec spec{};
    spec.setop_kind = static_cast<int32_t>(kind);

    const uint64_t cap = lhs.row_count + rhs.row_count;
    TcrDeviceBuffer d_out_side(cap, state.device_id);
    TcrDeviceBuffer d_out_ids(cap * sizeof(uint32_t), state.device_id);

    TqexTcrSetOpResult res;
    std::memset(&res, 0, sizeof(res));
    res.capacity_rows = cap;
    res.d_out_side = d_out_side.As<uint8_t>();
    res.d_out_row_ids = d_out_ids.As<uint32_t>();

    EnsureTableFlatOnGpu(lhs, state.device_id);
    EnsureTableFlatOnGpu(rhs, state.device_id);

    {
        // Compare derived keys, then gather original values (including interval
        // components) by side and row ID. Never rank two domains separately.
        auto lk = ShareTcrTable(lhs);
        auto rk = ShareTcrTable(rhs);
        for (size_t c = 0; c < ncols; ++c) {
            if (kind != TQEX_SETOP_UNION_ALL && node.output_types[c].id() == LogicalTypeId::INTERVAL) {
                lk.columns[c] = TcrTemporalComparisonKey(state, lhs.columns[c]);
                rk.columns[c] = TcrTemporalComparisonKey(state, rhs.columns[c]);
            }
        }
        if (ncols > TQEX_TCR_RA_MAX_KEYS) {
            std::vector<TcrDeviceTable> parts;
            parts.push_back(std::move(lk));
            parts.push_back(std::move(rk));
            auto all = ConcatTcrTablesOnGpu(state, parts, node.output_types, node.output_bindings);
            TcrDeviceTable codes;
            codes.row_count = cap;
            codes.device_id = state.device_id;
            codes.columns.push_back(RankCompositeKeys(state, all.columns, {}));
            lk = SliceTcrTable(codes, 0, lhs.row_count, state.device_id);
            rk = SliceTcrTable(codes, lhs.row_count, rhs.row_count, state.device_id);
        }
        spec.num_cols = static_cast<uint32_t>(lk.columns.size());
        std::vector<TqexTcrColumnView> lv, rv;
        const auto left = lk.BuildTableDesc(lv);
        const auto right = rk.BuildTableDesc(rv);
        DispatchTcrSetOp(left, right, spec, res, state.device_id);
    }
    state.RecordVariant("setop.tcr_native_gpu", "tcr_setop");
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_n = res.out_row_count;
    if (out_n == 0ULL) {
        return MakeEmptyTableFromSchemaB(node.output_types, node.output_bindings, state.device_id);
    }

    // Build GPU side predicate (side == 0) and masked LHS / RHS gather index vectors.
    TcrDeviceColumn side_col;
    side_col.logical_type = LogicalType::UTINYINT;
    side_col.dtype = TQEX_TCR_U8;
    side_col.row_count = out_n;
    side_col.device_id = state.device_id;
    side_col.data = std::move(d_out_side);

    TcrDeviceColumn rid_col;
    rid_col.logical_type = LogicalType::INTEGER;
    rid_col.dtype = TQEX_TCR_I32;
    rid_col.row_count = out_n;
    rid_col.device_id = state.device_id;
    rid_col.data = std::move(d_out_ids);

    // is_lhs = (side == 0)
    TqexExprProgramDesc is_lhs_prog;
    std::memset(&is_lhs_prog, 0, sizeof(is_lhs_prog));
    is_lhs_prog.num_instructions = 3;
    is_lhs_prog.output_reg = 2;
    is_lhs_prog.output_dtype = TQEX_TCR_BOOL;
    is_lhs_prog.num_inputs = 1;
    is_lhs_prog.max_live_regs = 3;
    SetJoinInstr(is_lhs_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_U8);
    SetJoinInstr(is_lhs_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0, TQEX_TCR_U8, 0LL);
    SetJoinInstr(is_lhs_prog.instructions[2], TQEX_EOP_EQUAL, 2, 0, 1, 0, TQEX_TCR_BOOL);
    std::vector<const TcrDeviceColumn *> side_in(1, &side_col);
    TcrDeviceColumn is_lhs_col =
        RunCompiledProgramOnGpu(state, is_lhs_prog, side_in, LogicalType::BOOLEAN);

    // lhs_idx = CASE WHEN is_lhs THEN rid ELSE -1 END
    TqexExprProgramDesc mask_lhs_prog;
    std::memset(&mask_lhs_prog, 0, sizeof(mask_lhs_prog));
    mask_lhs_prog.num_instructions = 4;
    mask_lhs_prog.output_reg = 3;
    mask_lhs_prog.output_dtype = TQEX_TCR_I32;
    mask_lhs_prog.num_inputs = 2;
    mask_lhs_prog.max_live_regs = 4;
    SetJoinInstr(mask_lhs_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
    SetJoinInstr(mask_lhs_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
    SetJoinInstr(mask_lhs_prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_I32, -1LL);
    SetJoinInstr(mask_lhs_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2, TQEX_TCR_I32);

    // rhs_idx = CASE WHEN is_lhs THEN -1 ELSE rid END
    TqexExprProgramDesc mask_rhs_prog = mask_lhs_prog;
    SetJoinInstr(mask_rhs_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 2, 1, TQEX_TCR_I32);

    std::vector<const TcrDeviceColumn *> idx_in;
    idx_in.push_back(&is_lhs_col);
    idx_in.push_back(&rid_col);
    TcrDeviceColumn lhs_idx_col =
        RunCompiledProgramOnGpu(state, mask_lhs_prog, idx_in, LogicalType::INTEGER);
    TcrDeviceColumn rhs_idx_col =
        RunCompiledProgramOnGpu(state, mask_rhs_prog, idx_in, LogicalType::INTEGER);

    TcrDeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(ncols);

    for (size_t c = 0; c < ncols; ++c) {
        TcrDeviceColumn lg = GatherTcrColumn(lhs.columns[c], lhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);
        TcrDeviceColumn rg = GatherTcrColumn(rhs.columns[c], rhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);

        TqexExprProgramDesc mux_prog;
        std::memset(&mux_prog, 0, sizeof(mux_prog));
        mux_prog.num_instructions = 4;
        mux_prog.output_reg = 3;
        mux_prog.output_dtype = static_cast<uint8_t>(lg.dtype);
        mux_prog.num_inputs = 3;
        mux_prog.max_live_regs = 4;
        if (lg.dtype == TQEX_TCR_I128) {
            mux_prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
        }
        if (lg.dtype == TQEX_TCR_VARCHAR) {
            mux_prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        }
        SetJoinInstr(mux_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
        SetJoinInstr(mux_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
                     static_cast<uint8_t>(lg.dtype));
        SetJoinInstr(mux_prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
                     static_cast<uint8_t>(rg.dtype));
        SetJoinInstr(mux_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2,
                     static_cast<uint8_t>(lg.dtype));

        std::vector<const TcrDeviceColumn *> mux_in;
        mux_in.push_back(&is_lhs_col);
        mux_in.push_back(&lg);
        mux_in.push_back(&rg);
        out.columns.push_back(
            RunCompiledProgramOnGpu(state, mux_prog, mux_in, node.output_types[c]));
    }

    return out;
}

namespace {

bool InlineProjectionIntoTopNExpr(unique_ptr<Expression> &expr_ptr, const TcrExecNode &proj) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t key = PackBindingKeyB(cr.binding);
        for (size_t i = 0u; i < proj.output_bindings.size(); ++i) {
            if (PackBindingKeyB(proj.output_bindings[i]) == key) {
                if (i >= proj.expressions.size() || !proj.expressions[i]) return false;
                expr_ptr = proj.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= proj.expressions.size() || !proj.expressions[idx]) return false;
        expr_ptr = proj.expressions[idx]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineProjectionIntoTopNExpr(child, proj)) ok = false;
    });
    return ok;
}

bool NormalizeJoinOrderExprAndCollect(unique_ptr<Expression> &expr_ptr, const TcrExecNode &join_node,
                                      const std::unordered_set<uint64_t> &join_bind_set,
                                      std::unordered_set<uint64_t> &needed_out) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t bk = PackBindingKeyB(cr.binding);
        if (join_bind_set.count(bk) == 0u) return false;
        needed_out.insert(bk);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= join_node.output_bindings.size() || idx >= join_node.output_types.size()) {
            return false;
        }
        const ColumnBinding b = join_node.output_bindings[idx];
        needed_out.insert(PackBindingKeyB(b));
        expr_ptr = make_uniq<BoundColumnRefExpression>(join_node.output_types[idx], b);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !NormalizeJoinOrderExprAndCollect(child, join_node, join_bind_set, needed_out)) {
            ok = false;
        }
    });
    return ok;
}

} // namespace

// Late-materialization fusion for bounded TOP_N over [0..2 PROJECTIONs] over COMPARISON_JOIN:
// gathers ONLY sort-key columns across all join output rows, runs SortV2 Top-N to find the K
// winning positions, maps only those K positions back to LHS/RHS row IDs, and gathers all wide
// payload columns + replays peeled projections on ONLY the K surviving output rows.
bool TryExecuteTopNOverJoin(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                            TcrDeviceTable &out_table) {
    if (topn_node.kind != TcrExecNodeKind::TOP_N || !state.forced_variant.empty() ||
        !topn_node.has_limit || topn_node.limit_val <= 0LL || topn_node.orders.empty() ||
        topn_node.children.size() != 1u || !topn_node.children[0]) {
        return false;
    }
    const uint64_t offset_m =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    if (offset_m > 1048576ULL || limit_k > 1048576ULL - offset_m) {
        return false;
    }

    std::vector<const TcrExecNode *> peeled_projs;
    const TcrExecNode *cur = topn_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && peeled_projs.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        if (cur->is_scalar_subquery_error_guard || !cur->projection_map.empty() ||
            cur->expressions.size() != cur->output_bindings.size() ||
            cur->expressions.size() != cur->output_types.size()) {
            return false;
        }
        std::unordered_set<uint64_t> seen_pb;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() ||
                ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
            const uint64_t bk = PackBindingKeyB(cur->output_bindings[i]);
            if (seen_pb.count(bk) != 0u) return false;
            seen_pb.insert(bk);
        }
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != TcrExecNodeKind::COMPARISON_JOIN ||
        cur->output_bindings.size() < 2u) {
        return false;
    }
    if (cur->join_type != JoinType::INNER && cur->join_type != JoinType::LEFT &&
        cur->join_type != JoinType::RIGHT && cur->join_type != JoinType::OUTER &&
        cur->join_type != JoinType::SINGLE) {
        return false;
    }
    const TcrExecNode *join_node = cur;

    std::unordered_set<uint64_t> join_bind_set;
    join_bind_set.reserve(join_node->output_bindings.size());
    for (size_t i = 0u; i < join_node->output_bindings.size(); ++i) {
        const uint64_t bk = PackBindingKeyB(join_node->output_bindings[i]);
        if (join_bind_set.count(bk) != 0u) return false;
        join_bind_set.insert(bk);
    }

    std::vector<unique_ptr<Expression> > order_exprs;
    order_exprs.reserve(topn_node.orders.size());
    std::unordered_set<uint64_t> needed_join_binds;
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        if (!topn_node.orders[i].expression || topn_node.orders[i].expression->IsVolatile() ||
            ExprContainsErrorFunction(*topn_node.orders[i].expression)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*topn_node.orders[i].expression);
        unique_ptr<Expression> cp = topn_node.orders[i].expression->Copy();
        for (size_t p = 0u; p < peeled_projs.size(); ++p) {
            if (!InlineProjectionIntoTopNExpr(cp, *peeled_projs[p])) {
                return false;
            }
        }
        if (cp->IsVolatile() || ExprContainsErrorFunction(*cp) ||
            !NormalizeJoinOrderExprAndCollect(cp, *join_node, join_bind_set, needed_join_binds)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*cp);
        order_exprs.push_back(std::move(cp));
    }
    if (needed_join_binds.empty() ||
        needed_join_binds.size() >= join_node->output_bindings.size()) {
        return false;
    }

    JoinLateMatContext ctx;
    ctx.target_join_node = join_node;
    ctx.needed_binds = needed_join_binds;
    TcrDeviceTable join_out;
    {
        ScopedJoinLateMatGuard guard(&ctx);
        join_out = ExecuteTcrExecNode(state, *join_node);
    }
    EnsureHostTableUploadedToGpu(state, join_out);
    EnsureCompactedOnGpu(join_out, state.device_id);

    if (join_out.row_count == 0ULL || offset_m >= join_out.row_count) {
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        out_table = MakeEmptyTableFromSchemaB(topn_node.output_types, topn_node.output_bindings,
                                              state.device_id);
        return true;
    }

    TcrDeviceTable key_table;
    key_table.row_count = join_out.row_count;
    key_table.device_id = state.device_id;
    std::vector<TqexSortKeySpec> key_specs;
    key_specs.reserve(order_exprs.size());
    for (size_t i = 0u; i < order_exprs.size(); ++i) {
        const TcrExecOrderSpec &ord = topn_node.orders[i];
        TcrDeviceColumn kcol =
            EvaluateExprOnGpu(state, join_out, *order_exprs[i], ExprLoweringSite::PROJECTION);
        TqexSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TQEX_TCR_ORDER_NULLS_LAST;
        } else {
            fl |= TQEX_TCR_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    CompactWideSortKeys(state, key_table, key_specs);
    std::vector<TqexTcrColumnView> key_views;
    key_views.reserve(key_table.columns.size());
    for (size_t c = 0u; c < key_table.columns.size(); ++c) {
        if (key_table.columns[c].IsIndexedStoreRef() && !key_table.columns[c].CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(key_table.columns[c], state.device_id);
        }
        key_views.push_back(key_table.columns[c].MakeViewAllowIndexed());
    }
    TqexTcrTableDesc key_desc;
    std::memset(&key_desc, 0, sizeof(key_desc));
    key_desc.num_cols = static_cast<uint32_t>(key_views.size());
    key_desc.row_count = key_table.row_count;
    key_desc.cols = key_views.empty() ? nullptr : &key_views[0];

    TqexSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(key_specs.size());
    splan.stable_tiebreak = 1u;
    splan.has_limit = 1u;
    splan.limit_k = limit_k;
    splan.offset_m = offset_m;
    splan.keys = &key_specs[0];

    const uint64_t out_cap = std::min<uint64_t>(limit_k, join_out.row_count - offset_m);
    TcrDeviceBuffer d_win_ids(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    DispatchSortV2MultiKey(key_desc, splan, d_win_ids.As<uint32_t>(), &out_count, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    state.RecordKernelLaunch(1ULL);

    key_table = TcrDeviceTable();
    if (out_count == 0ULL) {
        out_table = MakeEmptyTableFromSchemaB(topn_node.output_types, topn_node.output_bindings,
                                              state.device_id);
        return true;
    }

    TcrDeviceTable stage;
    stage.row_count = out_count;
    stage.device_id = state.device_id;
    stage.bindings = join_node->output_bindings;
    if (ctx.captured) {
        join_out = TcrDeviceTable();
        TcrDeviceBuffer d_top_lhs(out_count * sizeof(int32_t), state.device_id);
        TcrDeviceBuffer d_top_rhs(out_count * sizeof(int32_t), state.device_id);
        TqexTcrColumnView sv_l, dv_l, sv_r, dv_r;
        std::memset(&sv_l, 0, sizeof(sv_l)); std::memset(&dv_l, 0, sizeof(dv_l));
        std::memset(&sv_r, 0, sizeof(sv_r)); std::memset(&dv_r, 0, sizeof(dv_r));
        sv_l.data = ctx.d_lhs_ids.Data(); sv_l.row_count = ctx.out_n; sv_l.dtype = TQEX_TCR_I32; sv_l.storage_kind = TQEX_TCR_STORAGE_FLAT;
        dv_l.data = d_top_lhs.Data(); dv_l.row_count = out_count; dv_l.dtype = TQEX_TCR_I32; dv_l.storage_kind = TQEX_TCR_STORAGE_FLAT;
        sv_r.data = ctx.d_rhs_ids.Data(); sv_r.row_count = ctx.out_n; sv_r.dtype = TQEX_TCR_I32; sv_r.storage_kind = TQEX_TCR_STORAGE_FLAT;
        dv_r.data = d_top_rhs.Data(); dv_r.row_count = out_count; dv_r.dtype = TQEX_TCR_I32; dv_r.storage_kind = TQEX_TCR_STORAGE_FLAT;
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.gather(&sv_l, d_win_ids.As<int32_t>(), out_count, 0u, &dv_l, state.device_id),
                       "TryExecuteTopNOverJoin:gather_lhs_ids");
        CheckTcrStatus(papi.gather(&sv_r, d_win_ids.As<int32_t>(), out_count, 0u, &dv_r, state.device_id),
                       "TryExecuteTopNOverJoin:gather_rhs_ids");
        state.RecordKernelLaunch(2ULL);
        AppendProjectedGatheredCols(ctx.lhs_src, join_node->left_projection_map,
                                    d_top_lhs.As<int32_t>(), out_count, ctx.lhs_nullable,
                                    state.device_id, stage);
        AppendProjectedGatheredCols(ctx.rhs_src, join_node->right_projection_map,
                                    d_top_rhs.As<int32_t>(), out_count, ctx.rhs_nullable,
                                    state.device_id, stage);
    } else {
        stage.columns.reserve(join_out.columns.size());
        for (size_t c = 0u; c < join_out.columns.size(); ++c) {
            stage.columns.push_back(GatherTcrColumn(
                join_out.columns[c], d_win_ids.As<int32_t>(), out_count, false, state.device_id));
        }
    }

    for (size_t p = peeled_projs.size(); p > 0u; --p) {
        stage = ApplyGpuProjectionOnVram(state, *peeled_projs[p - 1u], stage);
    }

    TcrDeviceTable res;
    res.row_count = stage.row_count;
    res.device_id = state.device_id;
    res.bindings = topn_node.output_bindings;
    if (topn_node.projection_map.empty()) {
        res.columns = std::move(stage.columns);
    } else {
        res.columns.reserve(topn_node.projection_map.size());
        for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) {
            res.columns.push_back(ShareTcrColumn(stage.columns[topn_node.projection_map[i]]));
        }
    }
    out_table = std::move(res);
    return true;
}

} // namespace tqex
} // namespace duckdb
