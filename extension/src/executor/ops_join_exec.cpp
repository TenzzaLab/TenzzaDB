// SPDX-License-Identifier: Apache-2.0
// Native GPU core join execution (ExecuteJoinOnTables: Hash/Range/NLJ J1..J6,
// Bloom pushdown, all 8 SQL join kinds) and bounded TOP_N-over-JOIN late materialization.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_window_ext.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"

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
namespace tenzza {

using namespace ops_detail;

namespace ops_detail {

void SetJoinInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
                  uint8_t s2, uint8_t rtype, int64_t imm_i64) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = rtype;
    ins.imm_i64 = imm_i64;
}

void AppendProjectedClonedCols(const DeviceTable &src, const vector<idx_t> &proj_map,
                               int32_t /*device_id*/, DeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(ShareColumn(src.columns[c]));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            dst.columns.push_back(ShareColumn(src.columns[proj_map[i]]));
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
        bindings_out.insert(PackBindingKey(cr.binding));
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

} // namespace ops_detail

namespace {

// Late-materialization hook for bounded TOP_N over JOIN: captures source tables + winning
// join pair row-ID buffers and gathers ONLY sort-key bindings across all join output rows.
struct JoinLateMatContext {
    const ExecNode *target_join_node;
    std::unordered_set<uint64_t> needed_binds;
    bool captured;
    uint64_t out_n;
    bool lhs_nullable;
    bool rhs_nullable;
    DeviceTable lhs_src;
    DeviceTable rhs_src;
    DeviceBuffer d_lhs_ids;
    DeviceBuffer d_rhs_ids;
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

bool TryCaptureJoinLateMatOutput(const ExecNode &node, const DeviceTable &lhs_src,
                                 const DeviceTable &rhs_src,
                                 const DeviceBuffer &lhs_ids_buf, const int32_t *lhs_ids_ptr,
                                 const DeviceBuffer &rhs_ids_buf, const int32_t *rhs_ids_ptr,
                                 uint64_t out_n, bool lhs_nullable, bool rhs_nullable,
                                 int32_t device_id, DeviceTable &out_key_tbl) {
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

    out_key_tbl = DeviceTable();
    out_key_tbl.row_count = out_n;
    out_key_tbl.device_id = device_id;
    out_key_tbl.bindings.reserve(ctx->needed_binds.size());
    out_key_tbl.columns.reserve(ctx->needed_binds.size());

    for (size_t i = 0u; i < lhs_cnt; ++i) {
        const ColumnBinding &b = node.output_bindings[i];
        if (ctx->needed_binds.count(PackBindingKey(b)) == 0u) continue;
        const size_t src_c =
            node.left_projection_map.empty() ? i : static_cast<size_t>(node.left_projection_map[i]);
        if (src_c >= lhs_src.columns.size()) return false;
        out_key_tbl.bindings.push_back(b);
        out_key_tbl.columns.push_back(
            GatherColumn(lhs_src.columns[src_c], lhs_ids_ptr, out_n, lhs_nullable, device_id));
    }
    for (size_t i = 0u; i < rhs_cnt; ++i) {
        const ColumnBinding &b = node.output_bindings[lhs_cnt + i];
        if (ctx->needed_binds.count(PackBindingKey(b)) == 0u) continue;
        const size_t src_c =
            node.right_projection_map.empty() ? i : static_cast<size_t>(node.right_projection_map[i]);
        if (src_c >= rhs_src.columns.size()) return false;
        out_key_tbl.bindings.push_back(b);
        out_key_tbl.columns.push_back(
            GatherColumn(rhs_src.columns[src_c], rhs_ids_ptr, out_n, rhs_nullable, device_id));
    }

    ctx->lhs_src = ShareTable(lhs_src);
    ctx->rhs_src = ShareTable(rhs_src);
    ctx->d_lhs_ids = lhs_ids_buf.Share();
    ctx->d_rhs_ids = rhs_ids_buf.Share();
    ctx->out_n = out_n;
    ctx->lhs_nullable = lhs_nullable;
    ctx->rhs_nullable = rhs_nullable;
    ctx->captured = true;
    return true;
}

uint8_t FlipRangeOp(uint8_t cmp_op) {
    switch (cmp_op) {
    case TENZZA_JOIN_CMP_LT:
        return static_cast<uint8_t>(TENZZA_JOIN_CMP_GT);
    case TENZZA_JOIN_CMP_LE:
        return static_cast<uint8_t>(TENZZA_JOIN_CMP_GE);
    case TENZZA_JOIN_CMP_GT:
        return static_cast<uint8_t>(TENZZA_JOIN_CMP_LT);
    case TENZZA_JOIN_CMP_GE:
        return static_cast<uint8_t>(TENZZA_JOIN_CMP_LE);
    default:
        return cmp_op;
    }
}

struct ScopedJoinBloomFilter {
    TenzzaJoinBloomFilterHandle handle;
    bool active;

    ScopedJoinBloomFilter() : active(false) {
        std::memset(&handle, 0, sizeof(handle));
    }
    ~ScopedJoinBloomFilter() {
        if (active) {
            const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
            if (api.join_bloom_destroy != nullptr) {
                (void)api.join_bloom_destroy(&handle);
            }
            active = false;
        }
    }

    ScopedJoinBloomFilter(const ScopedJoinBloomFilter &) = delete;
    ScopedJoinBloomFilter &operator=(const ScopedJoinBloomFilter &) = delete;
};

// Appends projected columns from `src` (applying `proj_map` if non-empty) gathered via `d_ids`.
void AppendProjectedGatheredCols(const DeviceTable &src, const vector<idx_t> &proj_map,
                                 const int32_t *d_ids, uint64_t out_rows,
                                 bool allow_null_sentinel, int32_t device_id,
                                 DeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(
                GatherColumn(src.columns[c], d_ids, out_rows, allow_null_sentinel, device_id));
        }
    } else {
        for (size_t i = 0; i < proj_map.size(); ++i) {
            const idx_t src_c = proj_map[i];
            dst.columns.push_back(GatherColumn(src.columns[src_c], d_ids, out_rows,
                                                  allow_null_sentinel, device_id));
        }
    }
}

// Native key and residual descriptors are independent of the projected result.
// Keep the original tables alive for the final row-id gather and share only
// those bindings actually read by the predicate.
bool ProjectJoinInputs(const DeviceTable &source, const std::unordered_set<uint64_t> &used,
                       DeviceTable &out) {
    out.row_count = source.row_count;
    out.device_id = source.device_id;
    for (size_t i = 0; i < source.bindings.size(); ++i) {
        if (!used.count(PackBindingKey(source.bindings[i]))) continue;
        if (i >= source.columns.size()) return false;
        out.bindings.push_back(source.bindings[i]);
        out.columns.push_back(ShareColumn(source.columns[i]));
    }
    return true;
}

// The spec evaluator has full-width comparison registers. Admit only an
// already typed Boolean comparison tree here, never a cast or arithmetic that
// would require different rounding, overflow or branch semantics.
bool TryLowerWideJoinComparison(const Expression &predicate, const DeviceTable &build,
                                const DeviceTable &probe, TenzzaExprProgramDesc &program) {
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    const auto lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.uses_int128 || !lowered.string_ops.empty() ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL || lowered.program.collation_is_non_binary ||
        lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS ||
        lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        build.columns.size() + probe.columns.size() > 32u) return false;
    program = lowered.program;
    program.num_inputs = static_cast<uint8_t>(build.columns.size() + probe.columns.size());
    for (uint16_t pc = 0; pc < program.num_instructions; ++pc) {
        auto &ins = program.instructions[pc];
        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: {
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
        case TENZZA_EOP_REFERENCE: case TENZZA_EOP_CONSTANT:
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_OR: case TENZZA_EOP_AND: case TENZZA_EOP_NOT:
            break;
        default: return false;
        }
    }
    return true;
}

DeviceBuffer MapCompactedJoinRowIdsOnGpu(ExecRuntimeState &state,
                                            const DeviceBuffer &d_orig_ids, uint64_t orig_count,
                                            const int32_t *d_match_ids, uint64_t match_count,
                                            bool allow_null_sentinel = false) {
    DeviceBuffer d_mapped;
    if (match_count == 0ULL) {
        return d_mapped;
    }
    d_mapped.Allocate(match_count * sizeof(int32_t), state.device_id);
    TenzzaColumnView src_v;
    std::memset(&src_v, 0, sizeof(src_v));
    src_v.d_data = d_orig_ids.Data();
    src_v.row_count = orig_count;
    src_v.dtype = TENZZA_DTYPE_I32;
    src_v.storage_kind = TENZZA_STORAGE_FLAT;

    DeviceBuffer d_valid;
    TenzzaColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.d_data = d_mapped.Data();
    dst_v.row_count = match_count;
    dst_v.dtype = TENZZA_DTYPE_I32;
    dst_v.storage_kind = TENZZA_STORAGE_FLAT;
    if (allow_null_sentinel) {
        d_valid.Allocate(BitmaskWordCount(match_count) * sizeof(uint64_t), state.device_id);
        dst_v.d_valid_bits = d_valid.As<uint64_t>();
        dst_v.has_nulls = 1u;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.gather(&src_v, d_match_ids, match_count, allow_null_sentinel ? 1u : 0u, &dst_v,
                    state.device_id),
        "ExecuteJoinNode:map_late_probe_ids");
    state.RecordKernelLaunch(1ULL);

    if (!allow_null_sentinel) {
        return d_mapped;
    }

    // Restore -1 sentinel wherever gather produced NULL (from an unmatched -1 join row ID)
    // so downstream GatherColumn(..., allow_null_sentinel=true) emits SQL NULL cleanly.
    DeviceColumn tmp_col;
    tmp_col.logical_type = LogicalType::INTEGER;
    tmp_col.dtype = TENZZA_DTYPE_I32;
    tmp_col.row_count = match_count;
    tmp_col.has_nulls = true;
    tmp_col.device_id = state.device_id;
    tmp_col.data = std::move(d_mapped);
    tmp_col.valid_bits = std::move(d_valid);

    TenzzaExprProgramDesc coal_prog;
    std::memset(&coal_prog, 0, sizeof(coal_prog));
    coal_prog.num_instructions = 3;
    coal_prog.output_reg = 2;
    coal_prog.output_dtype = TENZZA_DTYPE_I32;
    coal_prog.num_inputs = 1;
    coal_prog.max_live_regs = 3;
    SetJoinInstr(coal_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I32);
    SetJoinInstr(coal_prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I32, -1LL);
    SetJoinInstr(coal_prog.instructions[2], TENZZA_EOP_COALESCE, 2, 0, 1, 0, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> cin(1u, &tmp_col);
    DeviceColumn coal_col =
        RunCompiledProgramOnGpu(state, coal_prog, cin, LogicalType::INTEGER);
    return std::move(coal_col.data);
}

bool InlineProjectionIntoTopNExpr(unique_ptr<Expression> &expr_ptr, const ExecNode &proj) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t key = PackBindingKey(cr.binding);
        for (size_t i = 0u; i < proj.output_bindings.size(); ++i) {
            if (PackBindingKey(proj.output_bindings[i]) == key) {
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

bool NormalizeJoinOrderExprAndCollect(unique_ptr<Expression> &expr_ptr, const ExecNode &join_node,
                                      const std::unordered_set<uint64_t> &join_bind_set,
                                      std::unordered_set<uint64_t> &needed_out) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t bk = PackBindingKey(cr.binding);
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
        needed_out.insert(PackBindingKey(b));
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

// Pure GPU post-filter helpers for complex non-inline residual predicates on
// LEFT / RIGHT / FULL / SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK / SINGLE joins.
DeviceColumn EvalBoolNotOnGpu(ExecRuntimeState &state, const DeviceColumn &bcol) {
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 2u;
    p.output_reg = 1u;
    p.output_dtype = TENZZA_DTYPE_BOOL;
    p.num_inputs = 1u;
    p.max_live_regs = 2u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[1], TENZZA_EOP_NOT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(1u, &bcol);
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
}

DeviceColumn EvalBoolBinOpOnGpu(ExecRuntimeState &state, uint8_t opcode, const DeviceColumn &a,
                                const DeviceColumn &b) {
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 3u;
    p.output_reg = 2u;
    p.output_dtype = TENZZA_DTYPE_BOOL;
    p.num_inputs = 2u;
    p.max_live_regs = 3u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[2], opcode, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(2u);
    ins[0] = &a;
    ins[1] = &b;
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
}

DeviceColumn EvalIsNullBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceColumn src = ShareColumn(col);
    if (!src.IsNativeNested() && (src.IsStoreRef() || src.IsTransientDict())) {
        EnsureFlatOnGpu(src, state.device_id);
    }
    if (!src.has_nulls || src.ValidBitsPtr() == nullptr) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, src.row_count,
                                       state.device_id);
    }
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 2u;
    p.output_reg = 1u;
    p.output_dtype = TENZZA_DTYPE_BOOL;
    p.num_inputs = 1u;
    p.max_live_regs = 2u;
    if (src.dtype == TENZZA_DTYPE_I128) {
        p.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                 static_cast<uint8_t>(src.dtype));
    SetJoinInstr(p.instructions[1], TENZZA_EOP_IS_NULL, 1u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(1u, &src);
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
}

// Builds an all-valid BOOL column of length `num_rows` where row r is true iff r appears in
// `d_ids_i32[0..count-1]`.
DeviceColumn BuildPresenceFlagsOnGpu(ExecRuntimeState &state, const int32_t *d_ids_i32,
                                     uint64_t count, uint64_t num_rows) {
    if (num_rows == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, false,
                                    state.device_id);
    }
    if (count == 0ULL || d_ids_i32 == nullptr) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, num_rows,
                                       state.device_id);
    }
    DeviceColumn ones_bool = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN,
                                                     count, state.device_id);
    DeviceColumn out_flags;
    if (TryScatterBoolMaskOnGpu(ones_bool, reinterpret_cast<const uint32_t *>(d_ids_i32), count,
                                num_rows, state.device_id, out_flags)) {
        state.RecordKernelLaunch(1ULL);
        return out_flags;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn hist = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, num_rows,
                                             0ULL, false, state.device_id);
    CheckPrimStatus(papi.device_memset(hist.data.Data(), 0, num_rows * sizeof(uint32_t),
                                       state.device_id),
                    "JoinPostFilter:zero_presence_hist");
    TenzzaColumnView hview = hist.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(reinterpret_cast<const uint32_t *>(d_ids_i32), nullptr,
                                           count, static_cast<uint32_t>(num_rows), &hview,
                                           state.device_id),
                    "JoinPostFilter:presence_hist");
    state.RecordKernelLaunch(1ULL);
    TenzzaExprProgramDesc p;
    std::memset(&p, 0, sizeof(p));
    p.num_instructions = 3u;
    p.output_reg = 2u;
    p.output_dtype = TENZZA_DTYPE_BOOL;
    p.num_inputs = 1u;
    p.max_live_regs = 3u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    SetJoinInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U32, 0LL);
    SetJoinInstr(p.instructions[2], TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(1u, &hist);
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
}

void SelectRowsByBoolAndMaskOnGpu(ExecRuntimeState &state, const DeviceColumn &flags_bool,
                                  bool invert_flags, const uint64_t *opt_bitmask_or_null,
                                  uint64_t num_rows, DeviceBuffer &d_out_ids,
                                  uint64_t &out_count) {
    out_count = 0ULL;
    if (num_rows == 0ULL) {
        return;
    }
    DeviceColumn eff = invert_flags ? EvalBoolNotOnGpu(state, flags_bool) : ShareColumn(flags_bool);
    EnsureFlatOnGpu(eff, state.device_id);
    d_out_ids.Allocate(num_rows * sizeof(int32_t), state.device_id);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.select_nonzero(eff.data.As<uint8_t>(), opt_bitmask_or_null, num_rows,
                                        d_out_ids.As<uint32_t>(), &out_count, state.device_id),
                    "JoinPostFilter:select_rows");
    state.RecordKernelLaunch(1ULL);
}

DeviceBuffer GatherI32BufferOnGpu(ExecRuntimeState &state, const int32_t *d_src_ids,
                                  uint64_t src_rows, const int32_t *d_sel_ids, uint64_t sel_rows) {
    DeviceBuffer out;
    if (sel_rows == 0ULL) {
        return out;
    }
    out.Allocate(sel_rows * sizeof(int32_t), state.device_id);
    TenzzaColumnView sv, dv;
    std::memset(&sv, 0, sizeof(sv));
    std::memset(&dv, 0, sizeof(dv));
    sv.d_data = const_cast<void *>(static_cast<const void *>(d_src_ids));
    sv.row_count = src_rows;
    sv.dtype = TENZZA_DTYPE_I32;
    sv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = out.Data();
    dv.row_count = sel_rows;
    dv.dtype = TENZZA_DTYPE_I32;
    dv.storage_kind = TENZZA_STORAGE_FLAT;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.gather(&sv, d_sel_ids, sel_rows, 0u, &dv, state.device_id),
                    "JoinPostFilter:gather_i32");
    state.RecordKernelLaunch(1ULL);
    return out;
}

DeviceBuffer ConcatTwoI32BuffersOnGpu(ExecRuntimeState &state, const DeviceBuffer &a, uint64_t na,
                                      const DeviceBuffer &b, uint64_t nb) {
    if (na == 0ULL) return (nb > 0ULL) ? b.Share() : DeviceBuffer();
    if (nb == 0ULL) return a.Share();
    DeviceBuffer out((na + nb) * sizeof(int32_t), state.device_id);
    TenzzaColumnView lv, rv, dv;
    std::memset(&lv, 0, sizeof(lv));
    std::memset(&rv, 0, sizeof(rv));
    std::memset(&dv, 0, sizeof(dv));
    lv.d_data = a.Data();
    lv.row_count = na;
    lv.dtype = TENZZA_DTYPE_I32;
    lv.storage_kind = TENZZA_STORAGE_FLAT;
    rv.d_data = b.Data();
    rv.row_count = nb;
    rv.dtype = TENZZA_DTYPE_I32;
    rv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = out.Data();
    dv.row_count = na + nb;
    dv.dtype = TENZZA_DTYPE_I32;
    dv.storage_kind = TENZZA_STORAGE_FLAT;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL, &dv,
                                           state.device_id),
                    "JoinPostFilter:cat_i32");
    state.RecordKernelLaunch(1ULL);
    return out;
}

// Evaluates exact SQL 3VL NULL-key pairs for unresolved MARK join rows when any non-NDF join
// condition key contains NULLs on either side.
void MarkNullKeyCandidatesOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                const std::vector<DeviceColumn> &extra_probe_keys,
                                const std::vector<DeviceColumn> &extra_build_keys,
                                const std::vector<TenzzaJoinKeySpec> &key_specs,
                                const LateProbePayloadOverride *late_override,
                                const DeviceColumn &has_true, DeviceColumn &has_null) {
    const uint64_t lhs_rows = lhs_table.row_count;
    const uint64_t rhs_rows = rhs_table.row_count;
    if (lhs_rows == 0ULL || rhs_rows == 0ULL || key_specs.empty()) {
        return;
    }
    bool any_non_ndf_null_p = false;
    bool any_non_ndf_null_b = false;
    DeviceColumn p_has_null_key;
    DeviceColumn b_has_null_key;
    for (size_t k = 0u; k < key_specs.size(); ++k) {
        if (key_specs[k].is_not_distinct_from != 0u) continue;
        if (k < extra_probe_keys.size() && extra_probe_keys[k].has_nulls) {
            DeviceColumn kn = EvalIsNullBoolOnGpu(state, extra_probe_keys[k]);
            p_has_null_key = any_non_ndf_null_p
                                 ? EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, p_has_null_key, kn)
                                 : std::move(kn);
            any_non_ndf_null_p = true;
        }
        if (k < extra_build_keys.size() && extra_build_keys[k].has_nulls) {
            DeviceColumn kn = EvalIsNullBoolOnGpu(state, extra_build_keys[k]);
            b_has_null_key = any_non_ndf_null_b
                                 ? EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, b_has_null_key, kn)
                                 : std::move(kn);
            any_non_ndf_null_b = true;
        }
    }
    if (!any_non_ndf_null_p && !any_non_ndf_null_b) {
        return;
    }

    // Build exact 3VL combined expression: cond_0 AND ... AND cond_{K-1} AND *node.join_predicate.
    unique_ptr<BoundConjunctionExpression> full_conj =
        make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        full_conj->children.push_back(make_uniq<BoundComparisonExpression>(
            node.join_conditions[k].comparison, node.join_conditions[k].left->Copy(),
            node.join_conditions[k].right->Copy()));
    }
    full_conj->children.push_back(node.join_predicate->Copy());
    std::unordered_set<uint64_t> conj_used;
    const bool have_binds = CollectJoinColRefBindings(*full_conj, conj_used);

    const uint64_t *lhs_fmask =
        lhs_table.has_filter_bitmask ? lhs_table.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceColumn resolved = EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, has_true, has_null);
    DeviceColumn unresolved = EvalBoolNotOnGpu(state, resolved);

    auto eval_pair_grid = [&](const int32_t *d_p_subset, uint64_t n_p,
                              const int32_t *d_b_subset_or_null, uint64_t n_b) {
        if (n_p == 0ULL || n_b == 0ULL) return;
        const uint64_t kMaxBatchPairs = 2097152ULL;
        const uint64_t chunk_p = std::max<uint64_t>(1ULL, kMaxBatchPairs / n_b);
        const PrimitivesApiTable &papi = GetPrimitivesApi();

        for (uint64_t p_off = 0ULL; p_off < n_p; p_off += chunk_p) {
            CheckQueryCancelled(state.exec_ctx.client);
            const uint64_t cur_p = std::min<uint64_t>(chunk_p, n_p - p_off);
            const uint64_t pairs = cur_p * n_b;
            DeviceColumn seq = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, pairs,
                                                    0ULL, false, state.device_id);
            seq.data = MakeArangeI32OnGpu(0LL, pairs, state.device_id);
            TenzzaExprProgramDesc divp, modp;
            std::memset(&divp, 0, sizeof(divp));
            std::memset(&modp, 0, sizeof(modp));
            divp.num_instructions = 3u; divp.output_reg = 2u; divp.output_dtype = TENZZA_DTYPE_I32;
            divp.num_inputs = 1u; divp.max_live_regs = 3u;
            SetJoinInstr(divp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
            SetJoinInstr(divp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I32,
                         static_cast<int64_t>(n_b));
            SetJoinInstr(divp.instructions[2], TENZZA_EOP_INT_DIV, 2u, 0u, 1u, 0u, TENZZA_DTYPE_I32);
            modp = divp;
            SetJoinInstr(modp.instructions[2], TENZZA_EOP_MOD, 2u, 0u, 1u, 0u, TENZZA_DTYPE_I32);
            std::vector<const DeviceColumn *> sins(1u, &seq);
            DeviceColumn local_p = RunCompiledProgramOnGpu(state, divp, sins, LogicalType::INTEGER);
            DeviceColumn local_b = RunCompiledProgramOnGpu(state, modp, sins, LogicalType::INTEGER);
            if (p_off > 0ULL) {
                TenzzaExprProgramDesc addp;
                std::memset(&addp, 0, sizeof(addp));
                addp.num_instructions = 3u; addp.output_reg = 2u; addp.output_dtype = TENZZA_DTYPE_I32;
                addp.num_inputs = 1u; addp.max_live_regs = 3u;
                SetJoinInstr(addp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
                SetJoinInstr(addp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I32,
                             static_cast<int64_t>(p_off));
                SetJoinInstr(addp.instructions[2], TENZZA_EOP_ADD, 2u, 0u, 1u, 0u, TENZZA_DTYPE_I32);
                std::vector<const DeviceColumn *> ains(1u, &local_p);
                local_p = RunCompiledProgramOnGpu(state, addp, ains, LogicalType::INTEGER);
            }
            DeviceBuffer pair_p_ids =
                GatherI32BufferOnGpu(state, d_p_subset, n_p, local_p.data.As<int32_t>(), pairs);
            DeviceBuffer pair_b_ids;
            const int32_t *b_ptr = local_b.data.As<int32_t>();
            if (d_b_subset_or_null != nullptr) {
                pair_b_ids = GatherI32BufferOnGpu(state, d_b_subset_or_null, n_b, b_ptr, pairs);
                b_ptr = pair_b_ids.As<int32_t>();
            }
            const DeviceTable *eff_l = &lhs_table;
            const DeviceTable *eff_r = &rhs_table;
            const int32_t *eff_p_ptr = pair_p_ids.As<int32_t>();
            const int32_t *eff_b_ptr = b_ptr;
            DeviceBuffer map_l, map_r;
            if (late_override != nullptr && late_override->orig_lhs != nullptr &&
                late_override->d_lhs_orig_ids != nullptr) {
                eff_l = late_override->orig_lhs;
                map_l = MapCompactedJoinRowIdsOnGpu(state, *late_override->d_lhs_orig_ids,
                                                    late_override->lhs_compacted_rows, eff_p_ptr,
                                                    pairs, false);
                eff_p_ptr = map_l.As<int32_t>();
            }
            if (late_override != nullptr && late_override->orig_rhs != nullptr &&
                late_override->d_rhs_orig_ids != nullptr) {
                eff_r = late_override->orig_rhs;
                map_r = MapCompactedJoinRowIdsOnGpu(state, *late_override->d_rhs_orig_ids,
                                                    late_override->rhs_compacted_rows, eff_b_ptr,
                                                    pairs, false);
                eff_b_ptr = map_r.As<int32_t>();
            }
            DeviceTable pair_tbl;
            pair_tbl.row_count = pairs;
            pair_tbl.device_id = state.device_id;
            for (size_t c = 0u; c < eff_l->columns.size(); ++c) {
                if (!have_binds || (c < eff_l->bindings.size() &&
                                    conj_used.count(PackBindingKey(eff_l->bindings[c])))) {
                    pair_tbl.bindings.push_back(eff_l->bindings[c]);
                    pair_tbl.columns.push_back(GatherColumn(
                        eff_l->columns[c], eff_p_ptr, pairs, false, state.device_id));
                }
            }
            for (size_t c = 0u; c < eff_r->columns.size(); ++c) {
                if (!have_binds || (c < eff_r->bindings.size() &&
                                    conj_used.count(PackBindingKey(eff_r->bindings[c])))) {
                    pair_tbl.bindings.push_back(eff_r->bindings[c]);
                    pair_tbl.columns.push_back(GatherColumn(
                        eff_r->columns[c], eff_b_ptr, pairs, false, state.device_id));
                }
            }
            DeviceColumn c_bool = EvaluateExprOnGpu(state, pair_tbl, *full_conj,
                                                    ExprLoweringSite::PROJECTION);
            DeviceColumn c_is_null = EvalIsNullBoolOnGpu(state, c_bool);
            EnsureFlatOnGpu(c_is_null, state.device_id);
            DeviceBuffer d_sel(pairs * sizeof(uint32_t), state.device_id);
            uint64_t null_hits = 0ULL;
            CheckPrimStatus(papi.select_nonzero(c_is_null.data.As<uint8_t>(), nullptr, pairs,
                                                d_sel.As<uint32_t>(), &null_hits, state.device_id),
                            "JoinPostFilter:mark_null_key_select");
            state.RecordKernelLaunch(1ULL);
            if (null_hits > 0ULL) {
                DeviceBuffer hit_p = GatherI32BufferOnGpu(
                    state, pair_p_ids.As<int32_t>(), pairs, d_sel.As<int32_t>(), null_hits);
                DeviceColumn more_null =
                    BuildPresenceFlagsOnGpu(state, hit_p.As<int32_t>(), null_hits, lhs_rows);
                has_null = EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, has_null, more_null);
            }
        }
    };

    if (any_non_ndf_null_p) {
        DeviceColumn unres_p_null =
            EvalBoolBinOpOnGpu(state, TENZZA_EOP_AND, unresolved, p_has_null_key);
        DeviceBuffer d_p_null;
        uint64_t n_p_null = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, unres_p_null, false, lhs_fmask, lhs_rows, d_p_null,
                                     n_p_null);
        eval_pair_grid(d_p_null.As<int32_t>(), n_p_null, nullptr, rhs_rows);
    }
    if (any_non_ndf_null_b) {
        DeviceBuffer d_b_null;
        uint64_t n_b_null = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, b_has_null_key, false, nullptr, rhs_rows, d_b_null,
                                     n_b_null);
        if (n_b_null > 0ULL) {
            DeviceColumn unres_p_nn =
                any_non_ndf_null_p
                    ? EvalBoolBinOpOnGpu(state, TENZZA_EOP_AND, unresolved,
                                         EvalBoolNotOnGpu(state, p_has_null_key))
                    : ShareColumn(unresolved);
            DeviceBuffer d_p_nn;
            uint64_t n_p_nn = 0ULL;
            SelectRowsByBoolAndMaskOnGpu(state, unres_p_nn, false, lhs_fmask, lhs_rows, d_p_nn,
                                         n_p_nn);
            eval_pair_grid(d_p_nn.As<int32_t>(), n_p_nn, d_b_null.As<int32_t>(), n_b_null);
        }
    }
}

DeviceTable FinishPostFilterNonInnerJoinOnGpu(
    ExecRuntimeState &state, const ExecNode &node, TenzzaJoinKind join_kind, bool flipped_sides,
    const DeviceTable &lhs_table, const DeviceTable &rhs_table,
    const std::vector<DeviceColumn> &extra_probe_keys,
    const std::vector<DeviceColumn> &extra_build_keys,
    const std::vector<TenzzaJoinKeySpec> &key_specs,
    const LateProbePayloadOverride *late_override, const DeviceBuffer &d_cand_probe_ids,
    const DeviceBuffer &d_cand_build_ids, uint64_t cand_n) {
    CheckQueryCancelled(state.exec_ctx.client);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table;
    const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    const uint64_t probe_rows = probe_src.row_count;
    const uint64_t build_rows = build_src.row_count;
    const uint64_t *probe_fmask =
        probe_src.has_filter_bitmask ? probe_src.filter_bitmask.As<uint64_t>() : nullptr;

    // 1. Evaluate complex residual predicate on candidate (probe, build) pairs on GPU.
    DeviceBuffer d_true_probe_ids;
    DeviceBuffer d_true_build_ids;
    uint64_t true_n = 0ULL;
    DeviceBuffer d_null_probe_ids;
    uint64_t null_n = 0ULL;

    if (cand_n > 0ULL) {
        const DeviceTable *pred_lhs_tbl = &lhs_table;
        const DeviceTable *pred_rhs_tbl = &rhs_table;
        const int32_t *cand_lhs_ptr =
            flipped_sides ? d_cand_build_ids.As<int32_t>() : d_cand_probe_ids.As<int32_t>();
        const int32_t *cand_rhs_ptr =
            flipped_sides ? d_cand_probe_ids.As<int32_t>() : d_cand_build_ids.As<int32_t>();
        DeviceBuffer mapped_pred_lhs, mapped_pred_rhs;
        if (late_override != nullptr && late_override->orig_lhs != nullptr &&
            late_override->d_lhs_orig_ids != nullptr) {
            pred_lhs_tbl = late_override->orig_lhs;
            mapped_pred_lhs = MapCompactedJoinRowIdsOnGpu(
                state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows,
                cand_lhs_ptr, cand_n, false);
            cand_lhs_ptr = mapped_pred_lhs.As<int32_t>();
        }
        if (late_override != nullptr && late_override->orig_rhs != nullptr &&
            late_override->d_rhs_orig_ids != nullptr) {
            pred_rhs_tbl = late_override->orig_rhs;
            mapped_pred_rhs = MapCompactedJoinRowIdsOnGpu(
                state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows,
                cand_rhs_ptr, cand_n, false);
            cand_rhs_ptr = mapped_pred_rhs.As<int32_t>();
        }

        std::unordered_set<uint64_t> pred_used;
        const bool have_pred_binds = CollectJoinColRefBindings(*node.join_predicate, pred_used);
        DeviceTable combined_pred;
        combined_pred.row_count = cand_n;
        combined_pred.device_id = state.device_id;
        for (size_t c = 0u; c < pred_lhs_tbl->columns.size(); ++c) {
            if (!have_pred_binds ||
                (c < pred_lhs_tbl->bindings.size() &&
                 pred_used.count(PackBindingKey(pred_lhs_tbl->bindings[c])))) {
                combined_pred.bindings.push_back(pred_lhs_tbl->bindings[c]);
                combined_pred.columns.push_back(GatherColumn(
                    pred_lhs_tbl->columns[c], cand_lhs_ptr, cand_n, false, state.device_id));
            }
        }
        for (size_t c = 0u; c < pred_rhs_tbl->columns.size(); ++c) {
            if (!have_pred_binds ||
                (c < pred_rhs_tbl->bindings.size() &&
                 pred_used.count(PackBindingKey(pred_rhs_tbl->bindings[c])))) {
                combined_pred.bindings.push_back(pred_rhs_tbl->bindings[c]);
                combined_pred.columns.push_back(GatherColumn(
                    pred_rhs_tbl->columns[c], cand_rhs_ptr, cand_n, false, state.device_id));
            }
        }

        DeviceColumn pred = EvaluateExprOnGpu(
            state, combined_pred, *node.join_predicate,
            (join_kind == TENZZA_JOIN_MARK) ? ExprLoweringSite::PROJECTION
                                            : ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.dtype != TENZZA_DTYPE_BOOL) {
            pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        }
        if (pred.IsStoreRef() || pred.IsTransientDict()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }

        DeviceBuffer d_true_sel(cand_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(
            papi.select_nonzero(pred.data.As<uint8_t>(),
                                pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, cand_n,
                                d_true_sel.As<uint32_t>(), &true_n, state.device_id),
            "JoinPostFilter:select_true");
        state.RecordKernelLaunch(1ULL);
        if (true_n > 0ULL) {
            d_true_probe_ids = GatherI32BufferOnGpu(state, d_cand_probe_ids.As<int32_t>(), cand_n,
                                                    d_true_sel.As<int32_t>(), true_n);
            d_true_build_ids = GatherI32BufferOnGpu(state, d_cand_build_ids.As<int32_t>(), cand_n,
                                                    d_true_sel.As<int32_t>(), true_n);
        }

        if (join_kind == TENZZA_JOIN_MARK && pred.has_nulls && !pred.valid_bits.Empty()) {
            DeviceColumn pred_null = EvalIsNullBoolOnGpu(state, pred);
            EnsureFlatOnGpu(pred_null, state.device_id);
            DeviceBuffer d_null_sel(cand_n * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(papi.select_nonzero(pred_null.data.As<uint8_t>(), nullptr, cand_n,
                                                d_null_sel.As<uint32_t>(), &null_n,
                                                state.device_id),
                            "JoinPostFilter:select_null");
            state.RecordKernelLaunch(1ULL);
            if (null_n > 0ULL) {
                d_null_probe_ids = GatherI32BufferOnGpu(
                    state, d_cand_probe_ids.As<int32_t>(), cand_n, d_null_sel.As<int32_t>(),
                    null_n);
            }
        }
    }

    // 2. MARK join: exact SQL 3VL per LHS row on GPU.
    if (join_kind == TENZZA_JOIN_MARK) {
        DeviceTable out;
        out.row_count = lhs_table.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out);
        ShareFilterBitmaskMeta(lhs_table, out);

        if (lhs_table.row_count == 0ULL) {
            out.columns.push_back(AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                                       0ULL, 0ULL, true, state.device_id));
            return out;
        }
        DeviceColumn has_true =
            BuildPresenceFlagsOnGpu(state, d_true_probe_ids.As<int32_t>(), true_n, probe_rows);
        DeviceColumn has_null =
            BuildPresenceFlagsOnGpu(state, d_null_probe_ids.As<int32_t>(), null_n, probe_rows);
        MarkNullKeyCandidatesOnGpu(state, node, lhs_table, rhs_table, extra_probe_keys,
                                   extra_build_keys, key_specs, late_override, has_true, has_null);

        // mark = CASE WHEN has_true THEN TRUE WHEN has_null THEN NULL ELSE FALSE END
        TenzzaExprProgramDesc mp;
        std::memset(&mp, 0, sizeof(mp));
        mp.num_instructions = 7u;
        mp.output_reg = 6u;
        mp.output_dtype = TENZZA_DTYPE_BOOL;
        mp.num_inputs = 2u;
        mp.max_live_regs = 7u;
        SetJoinInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 1LL);
        SetJoinInstr(mp.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0LL);
        SetJoinInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0LL);
        mp.instructions[4].flags = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
        SetJoinInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 1u, 4u, 3u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[6], TENZZA_EOP_CASE_WHEN, 6u, 0u, 2u, 5u, TENZZA_DTYPE_BOOL);
        std::vector<const DeviceColumn *> mins(2u);
        mins[0] = &has_true;
        mins[1] = &has_null;
        DeviceColumn mark_col = RunCompiledProgramOnGpu(state, mp, mins, LogicalType::BOOLEAN);
        out.columns.push_back(std::move(mark_col));
        return out;
    }

    // 3. SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI: compact matching/non-matching probe rows.
    if (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI) {
        DeviceColumn matched_probe =
            BuildPresenceFlagsOnGpu(state, d_true_probe_ids.As<int32_t>(), true_n, probe_rows);
        DeviceBuffer d_surv_probe;
        uint64_t surv_n = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, matched_probe, join_kind == TENZZA_JOIN_ANTI,
                                     probe_fmask, probe_rows, d_surv_probe, surv_n);
        if (surv_n == 0ULL) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
        DeviceTable out;
        out.row_count = surv_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        if (flipped_sides) {
            if (late_override != nullptr && late_override->orig_rhs != nullptr &&
                late_override->d_rhs_orig_ids != nullptr) {
                DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
                    state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows,
                    d_surv_probe.As<int32_t>(), surv_n, false);
                AppendProjectedGatheredCols(*late_override->orig_rhs, node.right_projection_map,
                                            d_mapped.As<int32_t>(), surv_n, false, state.device_id,
                                            out);
            } else {
                AppendProjectedGatheredCols(rhs_table, node.right_projection_map,
                                            d_surv_probe.As<int32_t>(), surv_n, false,
                                            state.device_id, out);
            }
        } else {
            if (late_override != nullptr && late_override->orig_lhs != nullptr &&
                late_override->d_lhs_orig_ids != nullptr) {
                DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
                    state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows,
                    d_surv_probe.As<int32_t>(), surv_n, false);
                AppendProjectedGatheredCols(*late_override->orig_lhs, node.left_projection_map,
                                            d_mapped.As<int32_t>(), surv_n, false, state.device_id,
                                            out);
            } else {
                AppendProjectedGatheredCols(lhs_table, node.left_projection_map,
                                            d_surv_probe.As<int32_t>(), surv_n, false,
                                            state.device_id, out);
            }
        }
        return out;
    }

    // 4. SINGLE join: verify count <= 1 per probe row on GPU, then emit matched + NULL-padded.
    if (join_kind == TENZZA_JOIN_SINGLE && true_n > 0ULL) {
        DeviceColumn cnt = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, probe_rows,
                                                0ULL, false, state.device_id);
        CheckPrimStatus(
            papi.device_memset(cnt.data.Data(), 0, probe_rows * sizeof(uint32_t), state.device_id),
            "JoinPostFilter:single_zero_cnt");
        TenzzaColumnView cview = cnt.MakeMutableView();
        CheckPrimStatus(
            papi.histogram_scatter(reinterpret_cast<const uint32_t *>(d_true_probe_ids.Data()),
                                   nullptr, true_n, static_cast<uint32_t>(probe_rows), &cview,
                                   state.device_id),
            "JoinPostFilter:single_cnt");
        state.RecordKernelLaunch(1ULL);
        TenzzaExprProgramDesc gt1;
        std::memset(&gt1, 0, sizeof(gt1));
        gt1.num_instructions = 3u;
        gt1.output_reg = 2u;
        gt1.output_dtype = TENZZA_DTYPE_BOOL;
        gt1.num_inputs = 1u;
        gt1.max_live_regs = 3u;
        SetJoinInstr(gt1.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
        SetJoinInstr(gt1.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U32, 1LL);
        SetJoinInstr(gt1.instructions[2], TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, 0u,
                     TENZZA_DTYPE_BOOL);
        std::vector<const DeviceColumn *> gins(1u, &cnt);
        DeviceColumn too_many = RunCompiledProgramOnGpu(state, gt1, gins, LogicalType::BOOLEAN);
        DeviceBuffer d_bad(std::max<uint64_t>(1ULL, probe_rows) * sizeof(uint32_t),
                           state.device_id);
        uint64_t bad_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(too_many.data.As<uint8_t>(), nullptr, probe_rows,
                                            d_bad.As<uint32_t>(), &bad_n, state.device_id),
                        "JoinPostFilter:single_check");
        state.RecordKernelLaunch(1ULL);
        if (bad_n > 0ULL) {
            throw InvalidInputException(
                "More than one row returned by a subquery used as an expression");
        }
    }

    // 5. LEFT / RIGHT / FULL / SINGLE: concat matched + unmatched LHS + unmatched RHS row IDs.
    const bool emit_unm_lhs =
        (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL ||
         join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm_rhs =
        (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);

    DeviceBuffer d_final_lhs = (true_n > 0ULL) ? d_true_probe_ids.Share() : DeviceBuffer();
    DeviceBuffer d_final_rhs = (true_n > 0ULL) ? d_true_build_ids.Share() : DeviceBuffer();
    uint64_t final_n = true_n;

    if (emit_unm_lhs && probe_rows > 0ULL) {
        DeviceColumn matched_lhs =
            BuildPresenceFlagsOnGpu(state, d_true_probe_ids.As<int32_t>(), true_n, probe_rows);
        DeviceBuffer d_unm_lhs;
        uint64_t unm_lhs_n = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, matched_lhs, true, probe_fmask, probe_rows, d_unm_lhs,
                                     unm_lhs_n);
        if (unm_lhs_n > 0ULL) {
            DeviceColumn neg1 = MakeConstantColumnOnGpu(
                Value::INTEGER(-1), LogicalType::INTEGER, unm_lhs_n, state.device_id);
            d_final_lhs = ConcatTwoI32BuffersOnGpu(state, d_final_lhs, final_n, d_unm_lhs, unm_lhs_n);
            d_final_rhs = ConcatTwoI32BuffersOnGpu(state, d_final_rhs, final_n, neg1.data, unm_lhs_n);
            final_n += unm_lhs_n;
        }
    }
    if (emit_unm_rhs && build_rows > 0ULL) {
        DeviceColumn matched_rhs =
            BuildPresenceFlagsOnGpu(state, d_true_build_ids.As<int32_t>(), true_n, build_rows);
        DeviceBuffer d_unm_rhs;
        uint64_t unm_rhs_n = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, matched_rhs, true, nullptr, build_rows, d_unm_rhs,
                                     unm_rhs_n);
        if (unm_rhs_n > 0ULL) {
            DeviceColumn neg1 = MakeConstantColumnOnGpu(
                Value::INTEGER(-1), LogicalType::INTEGER, unm_rhs_n, state.device_id);
            d_final_lhs = ConcatTwoI32BuffersOnGpu(state, d_final_lhs, final_n, neg1.data, unm_rhs_n);
            d_final_rhs = ConcatTwoI32BuffersOnGpu(state, d_final_rhs, final_n, d_unm_rhs, unm_rhs_n);
            final_n += unm_rhs_n;
        }
    }

    if (final_n == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    const bool lhs_nullable = emit_unm_rhs;
    const bool rhs_nullable = emit_unm_lhs;
    const DeviceTable *eff_lhs_tbl = &lhs_table;
    const DeviceTable *eff_rhs_tbl = &rhs_table;
    DeviceBuffer d_mapped_lhs, d_mapped_rhs;
    const int32_t *eff_lhs_ids = d_final_lhs.As<int32_t>();
    const int32_t *eff_rhs_ids = d_final_rhs.As<int32_t>();
    if (late_override != nullptr && late_override->orig_lhs != nullptr &&
        late_override->d_lhs_orig_ids != nullptr) {
        eff_lhs_tbl = late_override->orig_lhs;
        if (!(late_override->lhs_compacted_rows == 0ULL && lhs_nullable)) {
            d_mapped_lhs = MapCompactedJoinRowIdsOnGpu(
                state, *late_override->d_lhs_orig_ids, late_override->lhs_compacted_rows,
                eff_lhs_ids, final_n, lhs_nullable);
            eff_lhs_ids = d_mapped_lhs.As<int32_t>();
        }
    }
    if (late_override != nullptr && late_override->orig_rhs != nullptr &&
        late_override->d_rhs_orig_ids != nullptr) {
        eff_rhs_tbl = late_override->orig_rhs;
        if (!(late_override->rhs_compacted_rows == 0ULL && rhs_nullable)) {
            d_mapped_rhs = MapCompactedJoinRowIdsOnGpu(
                state, *late_override->d_rhs_orig_ids, late_override->rhs_compacted_rows,
                eff_rhs_ids, final_n, rhs_nullable);
            eff_rhs_ids = d_mapped_rhs.As<int32_t>();
        }
    }

    const DeviceBuffer &lhs_buf_owner = !d_mapped_lhs.Empty() ? d_mapped_lhs : d_final_lhs;
    const DeviceBuffer &rhs_buf_owner = !d_mapped_rhs.Empty() ? d_mapped_rhs : d_final_rhs;
    DeviceTable late_out;
    if (TryCaptureJoinLateMatOutput(node, *eff_lhs_tbl, *eff_rhs_tbl, lhs_buf_owner, eff_lhs_ids,
                                    rhs_buf_owner, eff_rhs_ids, final_n, lhs_nullable, rhs_nullable,
                                    state.device_id, late_out)) {
        return late_out;
    }

    DeviceTable out;
    out.row_count = final_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    AppendProjectedGatheredCols(*eff_lhs_tbl, node.left_projection_map, eff_lhs_ids, final_n,
                                lhs_nullable, state.device_id, out);
    AppendProjectedGatheredCols(*eff_rhs_tbl, node.right_projection_map, eff_rhs_ids, final_n,
                                rhs_nullable, state.device_id, out);
    return out;
}

} // namespace

void RecordExecutedJoinVariant(ExecRuntimeState &state, int32_t executed_variant) {
    const auto variant = static_cast<TenzzaJoinVariant>(executed_variant);
    const char *id = JoinVariantToRegistryId(variant);
    if (!*id) throw InternalException("Native join returned an unknown physical variant");
    state.RecordVariant(id, JoinVariantToFamily(variant));
}

// Core join executor shared by COMPARISON_JOIN, ANY_JOIN, CROSS_PRODUCT, DELIM_JOIN,
// and F5 SIP pushdown (`ops_join_sip.cpp`).
DeviceTable ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node,
                                   const DeviceTable &lhs_table,
                                   const DeviceTable &rhs_table,
                                   const LateProbePayloadOverride *late_override,
                                   const TenzzaJoinBloomFilterHandle *sip_bloom,
                                   bool sip_bloom_on_lhs) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin()) {
        throw NotImplementedException(
            "Native GPU hash_join_v2 symbols unavailable in libtenzza_engine.so");
    }

    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER;
    bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides)) {
        throw NotImplementedException("Unsupported SQL JoinType in GPU executor");
    }

    int32_t forced_join_hint = TENZZA_JOIN_VARIANT_AUTO;
    const bool has_forced_join = TryParseForcedJoinVariant(state.forced_variant, forced_join_hint);

    // Algebraic rewrites: extremal/distinct-2 build reduction + general build-tuple dedup for
    // skewed residual SEMI/ANTI/MARK joins, and O(P + B) decomposition of disjunctive OR equi-joins.
    if (!has_forced_join) {
        DeviceTable rewrite_out;
        if (TryExecuteJoinAlgebraicRewrite(state, node, lhs_table, rhs_table, late_override,
                                           rewrite_out)) {
            return rewrite_out;
        }
    }

    // Hardware-grounded runtime AQE build/probe side swap for INNER and CROSS joins using
    // actual observed surviving rows & row widths, never placing a masked table onto build
    // and honoring any caller-supplied SIP Bloom's exact build side.
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    bool inner_swapped = false;
    if (join_kind == TENZZA_JOIN_INNER && !flipped_sides && !lhs_table.has_filter_bitmask) {
        RuntimeJoinSideForce forced_side = RuntimeJoinSideForce::AUTO;
        if (sip_bloom != nullptr) {
            forced_side = sip_bloom_on_lhs ? RuntimeJoinSideForce::FORCE_LHS_BUILD
                                           : RuntimeJoinSideForce::FORCE_RHS_BUILD;
        }
        const bool prefer_lhs_build = ShouldSwapInnerSidesAtRuntime(
            hw, lhs_table, rhs_table, node.join_type, forced_side,
            static_cast<uint32_t>(node.join_conditions.size()));
        if (prefer_lhs_build && (!has_forced_join || IsCoreJoinVariant(forced_join_hint))) {
            inner_swapped = true;
        }
    }
    const bool swapped = flipped_sides || inner_swapped;

    // Logical probe = LHS (unless swapped -> RHS); logical build = RHS (unless swapped -> LHS).
    const DeviceTable &probe_src = swapped ? rhs_table : lhs_table;
    const DeviceTable &build_src = swapped ? lhs_table : rhs_table;
    if (build_src.has_filter_bitmask) {
        throw InternalException("ExecuteJoinOnTables received an uncompacted build filter bitmask");
    }

    const size_t key_count = node.join_conditions.size();
    if (key_count > UINT32_MAX || probe_src.columns.size() > UINT32_MAX - key_count ||
        build_src.columns.size() > UINT32_MAX - key_count) {
        throw NotImplementedException("Join key or column count exceeds the descriptor index range");
    }
    const bool wide_keys = key_count > TENZZA_JOIN_MAX_KEYS;
    if (wide_keys && has_forced_join && !IsCoreJoinVariant(forced_join_hint)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
    }

    DeviceTable pred_probe, pred_build;
    TenzzaExprProgramDesc residual_prog{};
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
            post_filter_residual = true;
        }
    }
    const bool post_filter_non_inner = post_filter_residual && (join_kind != TENZZA_JOIN_INNER);
    const TenzzaJoinKind exec_join_kind = post_filter_non_inner ? TENZZA_JOIN_INNER : join_kind;
    const size_t base_build_cols = has_inline_residual ? pred_build.columns.size() : 0u;
    const size_t base_probe_cols = has_inline_residual ? pred_probe.columns.size() : 0u;
    if (has_inline_residual) {
        // Layout: [build residual, build keys, probe residual, probe keys].
        const uint64_t count = uint64_t(base_build_cols) + base_probe_cols + 2ULL * key_count;
        if (count > UINT8_MAX) throw NotImplementedException("Join predicate exceeds expression addressing range");
        for (uint16_t pc = 0; pc < residual_prog.num_instructions; ++pc) {
            auto &ins = residual_prog.instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg >= base_build_cols) {
                ins.src0_reg = static_cast<uint8_t>(ins.src0_reg + key_count);
            }
        }
        residual_prog.num_inputs = static_cast<uint8_t>(count);
    }

    std::vector<DeviceColumn> extra_probe_keys;
    std::vector<DeviceColumn> extra_build_keys;
    std::vector<TenzzaColumnView> probe_views;
    std::vector<TenzzaColumnView> build_views;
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

    std::vector<TenzzaJoinKeySpec> key_specs;
    key_specs.reserve(node.join_conditions.size());
    extra_probe_keys.reserve(node.join_conditions.size());
    extra_build_keys.reserve(node.join_conditions.size());

    uint32_t num_equi = 0u;
    uint32_t num_non_equi = 0u;
    uint32_t ndf_mask = 0u;
    bool ordinary_equality = true;

    for (size_t k = 0; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);

        TenzzaJoinRangeOp range_op = TENZZA_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, range_op, is_ndf)) {
            throw NotImplementedException("Unsupported join comparison operator");
        }

        // Evaluate condition left on lhs_table and right on rhs_table.
        DeviceColumn l_key =
            EvaluateExprOnGpu(state, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn r_key =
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
        TenzzaColumnView placeholder_view;
        std::memset(&placeholder_view, 0, sizeof(placeholder_view));
        probe_views.push_back(placeholder_view);
        build_views.push_back(placeholder_view);

        TenzzaJoinKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.build_col_idx = b_idx;
        ks.probe_col_idx = p_idx;
        ks.is_not_distinct_from = is_ndf ? 1u : 0u;
        ks.cmp_op = cmp_u8;
        key_specs.push_back(ks);

        if (cmp_u8 == TENZZA_JOIN_CMP_EQ) {
            ++num_equi;
        } else {
            ++num_non_equi;
        }
        if (is_ndf) ndf_mask |= JoinNullSafeBit(k);
        ordinary_equality &= cmp_u8 == TENZZA_JOIN_CMP_EQ && !is_ndf;
    }
    if (!SupportsJoinKeyLayout(exec_join_kind, key_count, num_equi != 0u, has_inline_residual,
                               ordinary_equality)) {
        throw NotImplementedException("Unsupported comparison join predicate or key descriptor count");
    }

    // Decide Core (J1/J2/J3) vs Spec (J4/J5/J6) routing.
    // Route pure-equi SEMI / ANTI and ordinary-equality no-residual MARK into Core
    // (getting J1 SMEM broadcast, build dedup, L2-batched J3, direct probe_fmask,
    // and 12.5 MB 1-bit/row bitmask output without duplicate Bloom builds).
    const uint64_t obs_build_rows = EffectiveObservedRows(build_src);
    const uint64_t obs_probe_rows = EffectiveObservedRows(probe_src);
    const uint32_t obs_build_bytes = EstimateObservedRowBytes(build_src);
    const uint32_t obs_probe_bytes = EstimateObservedRowBytes(probe_src);
    const bool has_breaker_child =
        (node.children.size() >= 2u) &&
        (IsPipelineBreakerJoinChild(node.children[0].get()) ||
         IsPipelineBreakerJoinChild(node.children[1].get()));

    bool use_spec = false;
    int32_t variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    if (has_forced_join) {
        const bool forced_is_specialized =
            (forced_join_hint == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST ||
             forced_join_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM ||
             forced_join_hint == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE);
        if ((state.disable_specializations && forced_is_specialized) ||
            !JoinVariantSupportsKeys(forced_join_hint, num_equi > 0u, num_non_equi > 0u, key_count)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
        }
        variant_hint = forced_join_hint;
        use_spec = !IsCoreJoinVariant(variant_hint);
    } else {
        const bool mark_needs_spec =
            (exec_join_kind == TENZZA_JOIN_MARK) && (!ordinary_equality || has_inline_residual);
        use_spec = !wide_keys && (needs_wide_registers || num_equi == 0u || num_non_equi > 0u ||
                                  mark_needs_spec);
        if (state.disable_specializations) {
            if (!use_spec) {
                const uint64_t min_j3_probe =
                    std::max<uint64_t>(obs_build_rows / 4ULL, 65536ULL);
                variant_hint = (ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows, num_equi) &&
                                obs_probe_rows >= min_j3_probe)
                                   ? TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED
                                   : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
            } else {
                variant_hint = (num_equi == 0u) ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ
                                                : TENZZA_JOIN_VARIANT_J6_SKEW_COOP;
            }
        } else if (!use_spec && num_equi > 0u && !wide_keys) {
            variant_hint = SelectJoinVariantAtRuntimeBreaker(
                hw, obs_build_rows, obs_build_bytes, obs_probe_rows, obs_probe_bytes, num_equi,
                has_breaker_child, exec_join_kind);
        }
    }

    // Lower shared-dictionary VARCHAR equi-join keys directly to exact-NULL U32 integer joins.
    bool lowered_shared_dict_u32 = false;
    for (size_t k = 0; k < extra_probe_keys.size() && k < extra_build_keys.size(); ++k) {
        DeviceColumn u32_b;
        DeviceColumn u32_p;
        if (TryBindSharedDictJoinKeyAsU32(state, extra_build_keys[k], extra_probe_keys[k],
                                          key_specs[k].cmp_op, u32_b, u32_p)) {
            extra_build_keys[k] = std::move(u32_b);
            extra_probe_keys[k] = std::move(u32_p);
            lowered_shared_dict_u32 = true;
        }
    }

    // Keep complete resident columns (including Tier-2 IndexedStoreRef FlexStr and canonical
    // VARCHAR_DICT_TRANSIENT keys) as zero-copy refs; encode native nested join keys for equality/range.
    bool has_transient_dict_key = false;
    for (size_t k = 0; k < extra_probe_keys.size(); ++k) {
        if (extra_probe_keys[k].IsNativeNested()) {
            extra_probe_keys[k] =
                EncodeNativeNestedSortKeyOnGpu(extra_probe_keys[k], state.device_id);
        } else if (extra_probe_keys[k].IsTransientDict()) {
            if (state.disable_specializations) {
                extra_probe_keys[k] =
                    MaterializeTransientDictToFlatOnGpu(extra_probe_keys[k], state.device_id);
            } else {
                if (!extra_probe_keys[k].dict_is_canonical) {
                    extra_probe_keys[k] =
                        CanonicalizeTransientDictOnGpu(extra_probe_keys[k], state.device_id);
                }
                if (extra_probe_keys[k].IsTransientDict()) {
                    has_transient_dict_key = true;
                }
            }
        } else if (JoinNeedsFlatKey(extra_probe_keys[k], state.device_id, use_spec)) {
            EnsureFlatOnGpu(extra_probe_keys[k], state.device_id);
        }
        probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeViewAllowIndexed();
    }
    for (size_t k = 0; k < extra_build_keys.size(); ++k) {
        if (extra_build_keys[k].IsNativeNested()) {
            extra_build_keys[k] =
                EncodeNativeNestedSortKeyOnGpu(extra_build_keys[k], state.device_id);
        } else if (extra_build_keys[k].IsTransientDict()) {
            if (state.disable_specializations) {
                extra_build_keys[k] =
                    MaterializeTransientDictToFlatOnGpu(extra_build_keys[k], state.device_id);
            } else {
                if (!extra_build_keys[k].dict_is_canonical) {
                    extra_build_keys[k] =
                        CanonicalizeTransientDictOnGpu(extra_build_keys[k], state.device_id);
                }
                if (extra_build_keys[k].IsTransientDict()) {
                    has_transient_dict_key = true;
                }
            }
        } else if (JoinNeedsFlatKey(extra_build_keys[k], state.device_id, use_spec)) {
            EnsureFlatOnGpu(extra_build_keys[k], state.device_id);
        }
        build_views[base_build_cols + k] = extra_build_keys[k].MakeViewAllowIndexed();
    }
    TenzzaTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(build_views.size());
    build_desc.row_count = build_src.row_count;
    build_desc.cols = build_views.empty() ? nullptr : build_views.data();

    TenzzaTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size());
    probe_desc.row_count = probe_src.row_count;
    probe_desc.cols = probe_views.empty() ? nullptr : probe_views.data();

    // Reuse caller-provided L2-bounded SIP Bloom on Core & Spec without rebuilding!
    // Drop a VARCHAR-hashed SIP Bloom when a key was lowered to shared-dict U32 codes.
    if (state.disable_specializations || lowered_shared_dict_u32) {
        sip_bloom = nullptr;
    }
    if (sip_bloom &&
        (sip_bloom->device_id != state.device_id ||
         sip_bloom->build_row_count != build_src.row_count ||
         sip_bloom->bloom_fp_pct > 50u ||
         (sip_bloom_on_lhs != swapped) ||
         num_equi == 0u || wide_keys)) {
        sip_bloom = nullptr;
    }

    // Build optional L2-bounded Blocked Bloom & ZoneMap filter for Spec J4 or when
    // GpuPostOptimizer marked `node.opt_prefer_sip_pushdown` on an HBM-scale probe join.
    ScopedJoinBloomFilter bloom;
    const bool want_spec_bloom =
        !state.disable_specializations && use_spec && num_equi > 0u && !wide_keys &&
        (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM ||
         (variant_hint == TENZZA_JOIN_VARIANT_AUTO &&
          (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI ||
           exec_join_kind == TENZZA_JOIN_MARK)));
    const bool want_opt_sip_bloom =
        !state.disable_specializations && !has_forced_join && num_equi > 0u && !wide_keys &&
        variant_hint != TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST && obs_build_rows > 4096ULL &&
        api.join_bloom_build != nullptr &&
        ShouldEnableRuntimeSipBloom(hw, obs_build_rows, obs_probe_rows) &&
        (exec_join_kind == TENZZA_JOIN_INNER || exec_join_kind == TENZZA_JOIN_SEMI ||
         exec_join_kind == TENZZA_JOIN_ANTI || exec_join_kind == TENZZA_JOIN_LEFT);
    if ((want_spec_bloom || want_opt_sip_bloom) && !sip_bloom) {
        CheckQueryCancelled(state.exec_ctx.client);
        const int32_t brc = api.join_bloom_build(
            &build_desc, &key_specs[0], static_cast<uint32_t>(key_specs.size()), &bloom.handle,
            state.device_id);
        if (brc == TENZZA_JOIN_OK) {
            bloom.active = true;
            state.RecordKernelLaunch(1ULL);
        } else if (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM) {
            ThrowOnJoinStatus(brc);
        }
    }
    const TenzzaJoinBloomFilterHandle *active_bloom = nullptr;
    if (sip_bloom != nullptr) {
        active_bloom = sip_bloom;
    } else if (bloom.active &&
               (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM ||
                bloom.handle.bloom_fp_pct <= 50u)) {
        active_bloom = &bloom.handle;
    }

    const bool is_mark = (exec_join_kind == TENZZA_JOIN_MARK);
    const bool is_semi_anti =
        (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI);
    const bool use_probe_fmask = !use_spec && probe_src.has_filter_bitmask;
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

    TenzzaJoinPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.join_kind = static_cast<int32_t>(exec_join_kind);
    plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    if (variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED && obs_build_rows > 0ULL) {
        const uint32_t min_pbits = (hw.l2_cache_bytes > (32ULL << 20)) ? 6u : 4u;
        const uint32_t j3_slot_b =
            20u + static_cast<uint32_t>(key_specs.size() > 1u ? (key_specs.size() - 1u) * 8u : 0u);
        plan.partition_bits =
            SelectAdaptiveL2RadixPartBits(hw, obs_build_rows, j3_slot_b, min_pbits, 8u);
    }
    plan.is_not_distinct_from_mask = ndf_mask;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.residual_expr_or_null = has_inline_residual ? &residual_prog : nullptr;
    plan.bloom_pushdown_or_null = active_bloom;
    if (use_probe_fmask) {
        plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    }
    if (use_bitmask_out) {
        plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
    }

    // Allocate output buffers with automatic resize on TENZZA_JOIN_ERR_BUFFER_TOO_SMALL.
    const bool probe_only = is_semi_anti &&
                            (!use_spec || (num_equi > 0u &&
                                           (variant_hint == TENZZA_JOIN_VARIANT_AUTO ||
                                            variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM)));
    const uint64_t probe_rows = probe_src.row_count, build_rows = build_src.row_count;
    if (probe_rows > INT32_MAX || build_rows > INT32_MAX)
        throw NotImplementedException("Join input exceeds signed row-id capacity");
    const uint64_t eff_probe_rows =
        (probe_src.has_filter_bitmask && probe_src.has_filter_surviving_count)
            ? std::min<uint64_t>(probe_rows, probe_src.filter_surviving_count)
            : probe_rows;
    uint64_t cap_pairs = use_bitmask_out ? 0ULL : eff_probe_rows;
    if (!use_bitmask_out && !is_mark && !is_semi_anti && exec_join_kind != TENZZA_JOIN_SINGLE) {
        const uint64_t base_rows = std::max(eff_probe_rows, build_rows);
        const bool is_outer = (exec_join_kind == TENZZA_JOIN_LEFT ||
                               exec_join_kind == TENZZA_JOIN_RIGHT ||
                               exec_join_kind == TENZZA_JOIN_FULL);
        const uint64_t headroom =
            (base_rows >= 33554432ULL) ? (is_outer ? (base_rows >> 3u) : (base_rows >> 4u))
                                       : 16777216ULL;
        cap_pairs = std::max<uint64_t>(
            64ULL, std::min<uint64_t>(2ULL * base_rows, base_rows + headroom));
    }

    DeviceBuffer d_probe_ids;
    DeviceBuffer d_build_ids;
    DeviceBuffer d_mark_vals;
    DeviceBuffer d_mark_valid;
    DeviceBuffer d_semi_bitmask;
    if (use_bitmask_out && probe_rows > 0ULL) {
        if (use_probe_fmask) {
            // Clone input probe filter_bitmask so Core intersects in-place without mutating shared owner.
            d_semi_bitmask = IntersectBitmasksOnGpu(
                probe_src.filter_bitmask, probe_src.filter_bitmask, probe_rows, state.device_id);
        } else {
            d_semi_bitmask.Allocate(BitmaskWordCount(probe_rows) * sizeof(uint64_t), state.device_id);
        }
    }

    TenzzaJoinResultDesc res;
    std::memset(&res, 0, sizeof(res));

    bool all_non_equi_are_range = (num_non_equi > 0u);
    for (size_t k = 0u; all_non_equi_are_range && k < key_specs.size(); ++k) {
        const uint8_t op = key_specs[k].cmp_op;
        if (op != TENZZA_JOIN_CMP_EQ && op != TENZZA_JOIN_CMP_LT && op != TENZZA_JOIN_CMP_LE &&
            op != TENZZA_JOIN_CMP_GT && op != TENZZA_JOIN_CMP_GE) {
            all_non_equi_are_range = false;
        }
    }
    const bool try_j7_range =
        !state.disable_specializations && api.HasJoinRangeSortMerge() && !wide_keys && !is_mark &&
        !use_bitmask_out && !has_inline_residual && !probe_src.has_filter_bitmask &&
        all_non_equi_are_range &&
        (variant_hint == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE ||
         (!has_forced_join && num_equi == 0u));
    bool j7_ran = false;
    if (try_j7_range) {
        if (has_transient_dict_key) {
            for (size_t k = 0; k < extra_probe_keys.size(); ++k) {
                if (extra_probe_keys[k].IsTransientDict()) {
                    EnsureFlatOnGpu(extra_probe_keys[k], state.device_id);
                    probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeView();
                }
            }
            for (size_t k = 0; k < extra_build_keys.size(); ++k) {
                if (extra_build_keys[k].IsTransientDict()) {
                    EnsureFlatOnGpu(extra_build_keys[k], state.device_id);
                    build_views[base_build_cols + k] = extra_build_keys[k].MakeView();
                }
            }
            has_transient_dict_key = false;
        }
        j7_ran = TryExecuteRangeSortMergeJoinOnGpu(
            state, build_src, probe_src, build_desc, probe_desc, plan, cap_pairs, d_probe_ids,
            d_build_ids, res);
    }

    for (int attempt = 0; !j7_ran && attempt < 8; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::memset(&res, 0, sizeof(res));
        res.capacity_pairs = cap_pairs;
        if (is_mark) {
            if (probe_src.row_count > 0ULL) {
                d_mark_vals.Allocate(probe_src.row_count, state.device_id);
                d_mark_valid.Allocate(BitmaskWordCount(probe_src.row_count) * sizeof(uint64_t),
                                      state.device_id);
                res.d_mark_values_out = d_mark_vals.As<uint8_t>();
                res.d_mark_valid_bits_out = d_mark_valid.As<uint64_t>();
                if (use_probe_fmask) {
                    res.d_probe_row_ids_out = reinterpret_cast<int32_t *>(
                        const_cast<uint64_t *>(probe_src.filter_bitmask.As<uint64_t>()));
                }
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
            use_spec ? api.join_spec_eval(&build_desc, &probe_desc, &plan, &res,
                                                  state.device_id)
                     : api.join_core_eval(&build_desc, &probe_desc, &plan, &res,
                                                  state.device_id);
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED && has_transient_dict_key) {
            for (size_t k = 0; k < extra_probe_keys.size(); ++k) {
                if (extra_probe_keys[k].IsTransientDict()) {
                    EnsureFlatOnGpu(extra_probe_keys[k], state.device_id);
                    probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeView();
                }
            }
            for (size_t k = 0; k < extra_build_keys.size(); ++k) {
                if (extra_build_keys[k].IsTransientDict()) {
                    EnsureFlatOnGpu(extra_build_keys[k], state.device_id);
                    build_views[base_build_cols + k] = extra_build_keys[k].MakeView();
                }
            }
            has_transient_dict_key = false;
            continue;
        }
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            const uint64_t next_cap = res.out_match_count;
            if (next_cap > std::numeric_limits<uint64_t>::max() / sizeof(int32_t)) ThrowOnJoinStatus(rc);
            if (next_cap <= cap_pairs || attempt == 7) {
                ThrowOnJoinStatus(rc);
            }
            cap_pairs = next_cap;
            continue;
        }
        if (rc != TENZZA_JOIN_OK) {
            ThrowOnJoinStatus(rc);
        }
        break;
    }

    RecordExecutedJoinVariant(state, res.executed_variant);
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_n = res.out_match_count;

    if (post_filter_non_inner) {
        return FinishPostFilterNonInnerJoinOnGpu(
            state, node, join_kind, flipped_sides, lhs_table, rhs_table, extra_probe_keys,
            extra_build_keys, key_specs, late_override, d_probe_ids, d_build_ids, out_n);
    }

    // 1. MARK join output: [projected LHS cols..., mark_bool_col].
    if (is_mark) {
        DeviceTable out;
        out.row_count = lhs_table.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out);
        ShareFilterBitmaskMeta(lhs_table, out);

        DeviceColumn mark_col;
        mark_col.logical_type = LogicalType::BOOLEAN;
        mark_col.dtype = TENZZA_DTYPE_BOOL;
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
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            }
            DeviceTable out;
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
        DeviceTable out;
        out.row_count = out_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        if (flipped_sides) {
            if (late_override != nullptr && late_override->orig_rhs != nullptr &&
                late_override->d_rhs_orig_ids != nullptr) {
                DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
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
                DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(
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
    const bool lhs_nullable = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL ||
                               join_kind == TENZZA_JOIN_SINGLE);

    const DeviceTable *eff_lhs_tbl = &lhs_table;
    const DeviceTable *eff_rhs_tbl = &rhs_table;
    DeviceBuffer d_mapped_lhs_buf, d_mapped_rhs_buf;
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
        CheckQueryCancelled(state.exec_ctx.client);
        // Late-gather ONLY columns referenced by join_predicate (never wide unreferenced
        // payload columns!), filter, remap row IDs, then gather projected outputs for final_n!
        std::unordered_set<uint64_t> pred_used;
        const bool have_pred_binds = CollectJoinColRefBindings(*node.join_predicate, pred_used);

        DeviceTable combined_pred;
        combined_pred.row_count = out_n;
        combined_pred.device_id = state.device_id;
        for (size_t c = 0u; c < eff_lhs_tbl->columns.size(); ++c) {
            if (!have_pred_binds ||
                (c < eff_lhs_tbl->bindings.size() &&
                 pred_used.count(PackBindingKey(eff_lhs_tbl->bindings[c])))) {
                combined_pred.bindings.push_back(eff_lhs_tbl->bindings[c]);
                combined_pred.columns.push_back(GatherColumn(
                    eff_lhs_tbl->columns[c], eff_lhs_ids, out_n, false, state.device_id));
            }
        }
        for (size_t c = 0u; c < eff_rhs_tbl->columns.size(); ++c) {
            if (!have_pred_binds ||
                (c < eff_rhs_tbl->bindings.size() &&
                 pred_used.count(PackBindingKey(eff_rhs_tbl->bindings[c])))) {
                combined_pred.bindings.push_back(eff_rhs_tbl->bindings[c]);
                combined_pred.columns.push_back(GatherColumn(
                    eff_rhs_tbl->columns[c], eff_rhs_ids, out_n, false, state.device_id));
            }
        }

        DeviceColumn pred = EvaluateExprOnGpu(state, combined_pred, *node.join_predicate,
                                                 ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.IsStoreRef()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        DeviceBuffer d_sel_ids(out_n * sizeof(uint32_t), state.device_id);
        uint64_t final_n = 0ULL;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                           out_n, d_sel_ids.As<uint32_t>(), &final_n,
                                           state.device_id),
                       "ExecuteJoinNode:post_filter_select_nonzero");
        state.RecordKernelLaunch(1ULL);

        if (final_n == 0ULL) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        }

        // Remap surviving match IDs through d_sel_ids and gather projected payload columns ONLY
        // for the final surviving rows!
        DeviceBuffer d_final_lhs(final_n * sizeof(int32_t), state.device_id);
        DeviceBuffer d_final_rhs(final_n * sizeof(int32_t), state.device_id);
        TenzzaColumnView sv_l, dv_l, sv_r, dv_r;
        std::memset(&sv_l, 0, sizeof(sv_l));
        std::memset(&dv_l, 0, sizeof(dv_l));
        std::memset(&sv_r, 0, sizeof(sv_r));
        std::memset(&dv_r, 0, sizeof(dv_r));
        sv_l.d_data = const_cast<void*>(static_cast<const void*>(eff_lhs_ids)); sv_l.row_count = out_n; sv_l.dtype = TENZZA_DTYPE_I32; sv_l.storage_kind = TENZZA_STORAGE_FLAT;
        dv_l.d_data = d_final_lhs.Data(); dv_l.row_count = final_n; dv_l.dtype = TENZZA_DTYPE_I32; dv_l.storage_kind = TENZZA_STORAGE_FLAT;
        sv_r.d_data = const_cast<void*>(static_cast<const void*>(eff_rhs_ids)); sv_r.row_count = out_n; sv_r.dtype = TENZZA_DTYPE_I32; sv_r.storage_kind = TENZZA_STORAGE_FLAT;
        dv_r.d_data = d_final_rhs.Data(); dv_r.row_count = final_n; dv_r.dtype = TENZZA_DTYPE_I32; dv_r.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(papi.gather(&sv_l, d_sel_ids.As<int32_t>(), final_n, 0u, &dv_l, state.device_id),
                       "ExecuteJoinNode:post_filter_remap_lhs");
        CheckPrimStatus(papi.gather(&sv_r, d_sel_ids.As<int32_t>(), final_n, 0u, &dv_r, state.device_id),
                       "ExecuteJoinNode:post_filter_remap_rhs");
        state.RecordKernelLaunch(2ULL);

        DeviceTable late_out;
        if (TryCaptureJoinLateMatOutput(node, *eff_lhs_tbl, *eff_rhs_tbl, d_final_lhs,
                                        d_final_lhs.As<int32_t>(), d_final_rhs,
                                        d_final_rhs.As<int32_t>(), final_n, false, false,
                                        state.device_id, late_out)) {
            return late_out;
        }

        DeviceTable out;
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
        const DeviceBuffer &lhs_buf_owner =
            (!d_mapped_lhs_buf.Empty()) ? d_mapped_lhs_buf : (swapped ? d_build_ids : d_probe_ids);
        const DeviceBuffer &rhs_buf_owner =
            (!d_mapped_rhs_buf.Empty()) ? d_mapped_rhs_buf : (swapped ? d_probe_ids : d_build_ids);
        DeviceTable late_out;
        if (TryCaptureJoinLateMatOutput(node, *eff_lhs_tbl, *eff_rhs_tbl, lhs_buf_owner,
                                        eff_lhs_ids, rhs_buf_owner, eff_rhs_ids, out_n,
                                        lhs_nullable, rhs_nullable, state.device_id, late_out)) {
            return late_out;
        }
    }

    DeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    AppendProjectedGatheredCols(*eff_lhs_tbl, node.left_projection_map, eff_lhs_ids, out_n,
                                lhs_nullable, state.device_id, out);
    AppendProjectedGatheredCols(*eff_rhs_tbl, node.right_projection_map, eff_rhs_ids, out_n,
                                rhs_nullable, state.device_id, out);
    return out;
}

// Late-materialization fusion for bounded TOP_N over [0..2 PROJECTIONs] over COMPARISON_JOIN:
// gathers ONLY sort-key columns across all join output rows, runs SortV2 Top-N to find the K
// winning positions, maps only those K positions back to LHS/RHS row IDs, and gathers all wide
// payload columns + replays peeled projections on ONLY the K surviving output rows.
bool TryExecuteTopNOverJoin(ExecRuntimeState &state, const ExecNode &topn_node,
                            DeviceTable &out_table) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (topn_node.kind != ExecNodeKind::TOP_N || !state.forced_variant.empty() ||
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

    std::vector<const ExecNode *> peeled_projs;
    const ExecNode *cur = topn_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && peeled_projs.size() < 4u &&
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
            const uint64_t bk = PackBindingKey(cur->output_bindings[i]);
            if (seen_pb.count(bk) != 0u) return false;
            seen_pb.insert(bk);
        }
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::COMPARISON_JOIN ||
        cur->output_bindings.size() < 2u) {
        return false;
    }
    if (cur->join_type != JoinType::INNER && cur->join_type != JoinType::LEFT &&
        cur->join_type != JoinType::RIGHT && cur->join_type != JoinType::OUTER &&
        cur->join_type != JoinType::SINGLE) {
        return false;
    }
    const ExecNode *join_node = cur;

    std::unordered_set<uint64_t> join_bind_set;
    join_bind_set.reserve(join_node->output_bindings.size());
    for (size_t i = 0u; i < join_node->output_bindings.size(); ++i) {
        const uint64_t bk = PackBindingKey(join_node->output_bindings[i]);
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
    DeviceTable join_out;
    {
        ScopedJoinLateMatGuard guard(&ctx);
        join_out = ExecuteExecNode(state, *join_node);
    }
    EnsureHostTableUploadedToGpu(state, join_out);
    EnsureCompactedOnGpu(join_out, state.device_id);

    if (join_out.row_count == 0ULL || offset_m >= join_out.row_count) {
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                              state.device_id);
        return true;
    }

    DeviceTable key_table;
    key_table.row_count = join_out.row_count;
    key_table.device_id = state.device_id;
    std::vector<TenzzaSortKeySpec> key_specs;
    key_specs.reserve(order_exprs.size());
    for (size_t i = 0u; i < order_exprs.size(); ++i) {
        const ExecOrderSpec &ord = topn_node.orders[i];
        DeviceColumn kcol =
            EvaluateExprOnGpu(state, join_out, *order_exprs[i], ExprLoweringSite::PROJECTION);
        TenzzaSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TENZZA_ORDER_NULLS_LAST;
        } else {
            fl |= TENZZA_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    CompactWideSortKeys(state, key_table, key_specs);
    std::vector<TenzzaColumnView> key_views;
    key_views.reserve(key_table.columns.size());
    for (size_t c = 0u; c < key_table.columns.size(); ++c) {
        if (key_table.columns[c].IsIndexedStoreRef() && !key_table.columns[c].CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(key_table.columns[c], state.device_id);
        }
        key_views.push_back(key_table.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc key_desc;
    std::memset(&key_desc, 0, sizeof(key_desc));
    key_desc.num_cols = static_cast<uint32_t>(key_views.size());
    key_desc.row_count = key_table.row_count;
    key_desc.cols = key_views.empty() ? nullptr : &key_views[0];

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = static_cast<uint32_t>(key_specs.size());
    splan.stable_tiebreak = 1u;
    splan.has_limit = 1u;
    splan.limit_k = limit_k;
    splan.offset_m = offset_m;
    splan.keys = &key_specs[0];

    const uint64_t out_cap = std::min<uint64_t>(limit_k, join_out.row_count - offset_m);
    DeviceBuffer d_win_ids(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    DispatchSortMultiKey(key_desc, splan, d_win_ids.As<uint32_t>(), &out_count, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    state.RecordKernelLaunch(1ULL);

    key_table = DeviceTable();
    if (out_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                              state.device_id);
        return true;
    }

    DeviceTable stage;
    stage.row_count = out_count;
    stage.device_id = state.device_id;
    stage.bindings = join_node->output_bindings;
    if (ctx.captured) {
        join_out = DeviceTable();
        DeviceBuffer d_top_lhs(out_count * sizeof(int32_t), state.device_id);
        DeviceBuffer d_top_rhs(out_count * sizeof(int32_t), state.device_id);
        TenzzaColumnView sv_l, dv_l, sv_r, dv_r;
        std::memset(&sv_l, 0, sizeof(sv_l)); std::memset(&dv_l, 0, sizeof(dv_l));
        std::memset(&sv_r, 0, sizeof(sv_r)); std::memset(&dv_r, 0, sizeof(dv_r));
        sv_l.d_data = ctx.d_lhs_ids.Data(); sv_l.row_count = ctx.out_n; sv_l.dtype = TENZZA_DTYPE_I32; sv_l.storage_kind = TENZZA_STORAGE_FLAT;
        dv_l.d_data = d_top_lhs.Data(); dv_l.row_count = out_count; dv_l.dtype = TENZZA_DTYPE_I32; dv_l.storage_kind = TENZZA_STORAGE_FLAT;
        sv_r.d_data = ctx.d_rhs_ids.Data(); sv_r.row_count = ctx.out_n; sv_r.dtype = TENZZA_DTYPE_I32; sv_r.storage_kind = TENZZA_STORAGE_FLAT;
        dv_r.d_data = d_top_rhs.Data(); dv_r.row_count = out_count; dv_r.dtype = TENZZA_DTYPE_I32; dv_r.storage_kind = TENZZA_STORAGE_FLAT;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.gather(&sv_l, d_win_ids.As<int32_t>(), out_count, 0u, &dv_l, state.device_id),
                       "TryExecuteTopNOverJoin:gather_lhs_ids");
        CheckPrimStatus(papi.gather(&sv_r, d_win_ids.As<int32_t>(), out_count, 0u, &dv_r, state.device_id),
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
            stage.columns.push_back(GatherColumn(
                join_out.columns[c], d_win_ids.As<int32_t>(), out_count, false, state.device_id));
        }
    }

    for (size_t p = peeled_projs.size(); p > 0u; --p) {
        stage = ApplyGpuProjectionOnVram(state, *peeled_projs[p - 1u], stage);
    }

    DeviceTable res;
    res.row_count = stage.row_count;
    res.device_id = state.device_id;
    res.bindings = topn_node.output_bindings;
    if (topn_node.projection_map.empty()) {
        res.columns = std::move(stage.columns);
    } else {
        res.columns.reserve(topn_node.projection_map.size());
        for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) {
            res.columns.push_back(ShareColumn(stage.columns[topn_node.projection_map[i]]));
        }
    }
    out_table = std::move(res);
    return true;
}

} // namespace tenzza
} // namespace duckdb
