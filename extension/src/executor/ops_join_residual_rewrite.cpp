// SPDX-License-Identifier: Apache-2.0
// Algebraic join rewrites for skewed residual SEMI/ANTI/MARK joins and
// disjunctive OR equi-joins (eliminating O(P * chain_len) and O(P * B) scans).
// Strict -std=c++11.

#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/ops_agg_ext.hpp"
#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

thread_local int g_join_algebraic_rewrite_depth = 0;

struct ScopedJoinRewriteGuard {
    ScopedJoinRewriteGuard() { ++g_join_algebraic_rewrite_depth; }
    ~ScopedJoinRewriteGuard() { --g_join_algebraic_rewrite_depth; }
    ScopedJoinRewriteGuard(const ScopedJoinRewriteGuard &) = delete;
    ScopedJoinRewriteGuard &operator=(const ScopedJoinRewriteGuard &) = delete;
};

enum ExprSideClass {
    SIDE_INVALID = 0,
    SIDE_CONST_ONLY = 1,
    SIDE_LEFT_ONLY = 2,
    SIDE_RIGHT_ONLY = 3,
    SIDE_BOTH = 4
};

ExprSideClass ClassifyExprSide(const Expression &expr,
                               const std::unordered_set<uint64_t> &left_binds,
                               const std::unordered_set<uint64_t> &right_binds) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) {
        return SIDE_INVALID;
    }
    std::unordered_set<uint64_t> used;
    if (!CollectJoinColRefBindings(expr, used)) {
        return SIDE_INVALID;
    }
    bool has_left = false;
    bool has_right = false;
    for (std::unordered_set<uint64_t>::const_iterator it = used.begin(); it != used.end(); ++it) {
        const bool in_l = (left_binds.count(*it) != 0u);
        const bool in_r = (right_binds.count(*it) != 0u);
        if (in_l && in_r) {
            return SIDE_INVALID;
        }
        if (in_l) {
            has_left = true;
        } else if (in_r) {
            has_right = true;
        } else {
            return SIDE_INVALID;
        }
    }
    if (has_left && has_right) return SIDE_BOTH;
    if (has_left) return SIDE_LEFT_ONLY;
    if (has_right) return SIDE_RIGHT_ONLY;
    return SIDE_CONST_ONLY;
}

bool BuildDisjointBindingSets(const DeviceTable &left_tbl, const DeviceTable &right_tbl,
                              std::unordered_set<uint64_t> &left_out,
                              std::unordered_set<uint64_t> &right_out) {
    left_out.clear();
    right_out.clear();
    left_out.reserve(left_tbl.bindings.size());
    right_out.reserve(right_tbl.bindings.size());
    for (size_t i = 0u; i < left_tbl.bindings.size(); ++i) {
        left_out.insert(PackBindingKey(left_tbl.bindings[i]));
    }
    for (size_t i = 0u; i < right_tbl.bindings.size(); ++i) {
        const uint64_t bk = PackBindingKey(right_tbl.bindings[i]);
        if (left_out.count(bk) != 0u) {
            return false;
        }
        right_out.insert(bk);
    }
    return true;
}

idx_t AllocateDisjointTableIndex(const DeviceTable &a, const DeviceTable &b) {
    idx_t max_ti = 0;
    bool any = false;
    for (size_t i = 0u; i < a.bindings.size(); ++i) {
        if (!any || a.bindings[i].table_index > max_ti) {
            max_ti = a.bindings[i].table_index;
            any = true;
        }
    }
    for (size_t i = 0u; i < b.bindings.size(); ++i) {
        if (!any || b.bindings[i].table_index > max_ti) {
            max_ti = b.bindings[i].table_index;
            any = true;
        }
    }
    return any ? (max_ti + 1) : static_cast<idx_t>(1);
}

bool IsExtremalGroupKeyType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    if (id == LogicalTypeId::SQLNULL || id == LogicalTypeId::INTERVAL ||
        id == LogicalTypeId::LIST || id == LogicalTypeId::STRUCT ||
        id == LogicalTypeId::MAP || id == LogicalTypeId::ARRAY) {
        return false;
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return TryMapLogicalTypeToBridgeDType(lt, dt);
}

bool IsExtremalValueType(const LogicalType &lt) {
    if (!IsExtremalGroupKeyType(lt)) {
        return false;
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(lt, dt)) {
        return false;
    }
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_BOOL ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128 ||
           dt == TENZZA_DTYPE_VARCHAR;
}

bool IsOrderOrNeqComparison(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_LESSTHAN ||
           cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_GREATERTHAN ||
           cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_NOTEQUAL;
}

void FlattenConjunctionOrExprs(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_OR) {
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (conj.children[i]) {
                    FlattenConjunctionOrExprs(*conj.children[i], out);
                }
            }
            return;
        }
    }
    out.push_back(&expr);
}

DeviceBuffer BuildValidityBitmaskNotOnGpu(ExecRuntimeState &state, const DeviceBuffer &in_bits,
                                          uint64_t row_count) {
    const uint64_t words = BitmaskWordCount(row_count);
    DeviceBuffer out_bits(words * sizeof(uint64_t), state.device_id);
    if (row_count == 0ULL) {
        return out_bits;
    }
    TenzzaColumnView v_in;
    std::memset(&v_in, 0, sizeof(v_in));
    v_in.d_valid_bits = in_bits.As<uint64_t>();
    v_in.row_count = row_count;
    v_in.dtype = TENZZA_DTYPE_U8;
    v_in.storage_kind = TENZZA_STORAGE_FLAT;
    v_in.has_nulls = 1u;

    TenzzaColumnView v_out;
    std::memset(&v_out, 0, sizeof(v_out));
    v_out.d_valid_bits = out_bits.As<uint64_t>();
    v_out.row_count = row_count;
    v_out.dtype = TENZZA_DTYPE_U8;
    v_out.storage_kind = TENZZA_STORAGE_FLAT;
    v_out.has_nulls = 1u;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_NOT, nullptr, &v_in, nullptr, 0LL,
                                           0LL, &v_out, state.device_id),
                    "JoinAlgebraicRewrite:VALIDITY_NOT");
    state.RecordKernelLaunch(1ULL);
    return out_bits;
}

DeviceBuffer BuildValidityBitmaskOrOnGpu(ExecRuntimeState &state, const DeviceBuffer &lhs_bits,
                                         const DeviceBuffer &rhs_bits, uint64_t row_count) {
    const uint64_t words = BitmaskWordCount(row_count);
    DeviceBuffer out_bits(words * sizeof(uint64_t), state.device_id);
    if (row_count == 0ULL) {
        return out_bits;
    }
    TenzzaColumnView v_lhs;
    std::memset(&v_lhs, 0, sizeof(v_lhs));
    v_lhs.d_valid_bits = lhs_bits.As<uint64_t>();
    v_lhs.row_count = row_count;
    v_lhs.dtype = TENZZA_DTYPE_U8;
    v_lhs.storage_kind = TENZZA_STORAGE_FLAT;
    v_lhs.has_nulls = 1u;

    TenzzaColumnView v_rhs;
    std::memset(&v_rhs, 0, sizeof(v_rhs));
    v_rhs.d_valid_bits = rhs_bits.As<uint64_t>();
    v_rhs.row_count = row_count;
    v_rhs.dtype = TENZZA_DTYPE_U8;
    v_rhs.storage_kind = TENZZA_STORAGE_FLAT;
    v_rhs.has_nulls = 1u;

    TenzzaColumnView v_out;
    std::memset(&v_out, 0, sizeof(v_out));
    v_out.d_valid_bits = out_bits.As<uint64_t>();
    v_out.row_count = row_count;
    v_out.dtype = TENZZA_DTYPE_U8;
    v_out.storage_kind = TENZZA_STORAGE_FLAT;
    v_out.has_nulls = 1u;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_OR, nullptr, &v_lhs, &v_rhs, 0LL,
                                           0LL, &v_out, state.device_id),
                    "JoinAlgebraicRewrite:VALIDITY_OR");
    state.RecordKernelLaunch(1ULL);
    return out_bits;
}

DeviceBuffer BuildNotNullMaskForColOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceTable one;
    one.row_count = col.row_count;
    one.device_id = state.device_id;
    one.columns.push_back(ShareColumn(col));
    unique_ptr<BoundOperatorExpression> pred = make_uniq<BoundOperatorExpression>(
        ExpressionType::OPERATOR_IS_NOT_NULL, LogicalType::BOOLEAN);
    pred->children.push_back(make_uniq<BoundReferenceExpression>(col.logical_type, 0u));
    DeviceColumn bcol = EvaluateExprOnGpu(state, one, *pred, ExprLoweringSite::WHERE_FILTER);
    DeviceBuffer bits = PackBoolColumnToBitmaskOnGpu(bcol, state.device_id);
    state.RecordKernelLaunch(1ULL);
    return bits;
}

DeviceColumn BuildMarkNullOrFalseColOnGpu(ExecRuntimeState &state, const DeviceColumn &cnt_star,
                                          const DeviceColumn &cnt_bv) {
    // Outputs NULL wherever count_star > count_bv (group contained >=1 NULL b_v),
    // and FALSE wherever count_star == count_bv (zero NULL b_v in group).
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 6u;
    prog.output_reg = 5u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 2u;
    prog.max_live_regs = 6u;
    SetJoinInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
    SetJoinInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_I64);
    SetJoinInstr(prog.instructions[2], TENZZA_EOP_GREATER_THAN, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3, 0, 0, 0, TENZZA_DTYPE_BOOL, 0LL);
    prog.instructions[3].flags = 1u; // kInstrFlagConstNull -> SQL NULL
    SetJoinInstr(prog.instructions[4], TENZZA_EOP_CONSTANT, 4, 0, 0, 0, TENZZA_DTYPE_BOOL, 0LL);
    SetJoinInstr(prog.instructions[5], TENZZA_EOP_CASE_WHEN, 5, 2, 3, 4, TENZZA_DTYPE_BOOL);

    std::vector<const DeviceColumn *> inputs;
    inputs.push_back(&cnt_star);
    inputs.push_back(&cnt_bv);
    return RunCompiledProgramOnGpu(state, prog, inputs, LogicalType::BOOLEAN);
}

DeviceColumn CombineMarkBoolOrOnGpu(ExecRuntimeState &state, const DeviceColumn &a,
                                    const DeviceColumn &b) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    SetJoinInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(prog.instructions[2], TENZZA_EOP_OR, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);

    std::vector<const DeviceColumn *> inputs;
    inputs.push_back(&a);
    inputs.push_back(&b);
    return RunCompiledProgramOnGpu(state, prog, inputs, LogicalType::BOOLEAN);
}

void AppendProjectedGatheredColsLocal(const DeviceTable &src, const vector<idx_t> &proj_map,
                                      const int32_t *d_ids, uint64_t out_rows,
                                      int32_t device_id, DeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0u; c < src.columns.size(); ++c) {
            dst.columns.push_back(
                GatherColumn(src.columns[c], d_ids, out_rows, false, device_id));
        }
    } else {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            dst.columns.push_back(
                GatherColumn(src.columns[proj_map[i]], d_ids, out_rows, false, device_id));
        }
    }
}

DeviceBuffer MapRowIdsNoNullOnGpu(ExecRuntimeState &state, const DeviceBuffer &d_orig_ids,
                                  uint64_t orig_count, const int32_t *d_sel_ids,
                                  uint64_t sel_count) {
    DeviceBuffer d_mapped;
    if (sel_count == 0ULL) {
        return d_mapped;
    }
    d_mapped.Allocate(sel_count * sizeof(int32_t), state.device_id);
    TenzzaColumnView src_v;
    std::memset(&src_v, 0, sizeof(src_v));
    src_v.d_data = d_orig_ids.Data();
    src_v.row_count = orig_count;
    src_v.dtype = TENZZA_DTYPE_I32;
    src_v.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.d_data = d_mapped.Data();
    dst_v.row_count = sel_count;
    dst_v.dtype = TENZZA_DTYPE_I32;
    dst_v.storage_kind = TENZZA_STORAGE_FLAT;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.gather(&src_v, d_sel_ids, sel_count, 0u, &dst_v, state.device_id),
                    "JoinAlgebraicRewrite:map_row_ids");
    state.RecordKernelLaunch(1ULL);
    return d_mapped;
}

struct DisjunctiveBranchPlan {
    std::vector<ExecJoinCondSpec> equi_conds;
    std::vector<const Expression *> extra_preds;
    std::vector<const Expression *> all_conjuncts;
    bool pure_equi;
    DisjunctiveBranchPlan() : pure_equi(true) {}
};

bool EvalDisjunctiveSemiAntiOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                  const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                  bool is_semi, bool flipped_sides,
                                  const std::vector<DisjunctiveBranchPlan> &branches,
                                  const std::vector<const Expression *> &shared_and,
                                  const LateProbePayloadOverride *late_override,
                                  DeviceTable &out_table);

// ============================================================================
// Deliverable 1A: Algebraic Extremal / Distinct-2 Rewrite for Residual
// SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK Joins
// ============================================================================

struct ExtractedEquiKey {
    const Expression *probe_expr;
    const Expression *build_expr;
    bool is_ndf;
    ExtractedEquiKey() : probe_expr(nullptr), build_expr(nullptr), is_ndf(false) {}
};

bool TryExecuteSemiAntiMarkExtremalRewrite(ExecRuntimeState &state, const ExecNode &node,
                                           const DeviceTable &lhs_table,
                                           const DeviceTable &rhs_table,
                                           TenzzaJoinKind join_kind, bool flipped_sides,
                                           const LateProbePayloadOverride *late_override,
                                           DeviceTable &out_table) {
    if (join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI &&
        join_kind != TENZZA_JOIN_MARK) {
        return false;
    }
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table;
    const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    if (build_src.row_count < 2ULL || probe_src.row_count == 0ULL || build_src.has_filter_bitmask) {
        return false;
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    if (!ShouldUseResidualJoinBuildGroupRewrite(hw, build_src.row_count, probe_src.row_count)) {
        return false;
    }

    std::unordered_set<uint64_t> probe_binds;
    std::unordered_set<uint64_t> build_binds;
    if (!BuildDisjointBindingSets(probe_src, build_src, probe_binds, build_binds)) {
        return false;
    }

    std::vector<ExtractedEquiKey> equi_keys;
    const Expression *res_probe_expr = nullptr;
    const Expression *res_build_expr = nullptr;
    ExpressionType res_cmp_op = ExpressionType::INVALID; // probe <op> build
    size_t non_equi_count = 0u;

    // 1. Inspect `node.join_conditions` (left = LHS, right = RHS).
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) {
            return false;
        }
        const Expression *pe = flipped_sides ? cond.right.get() : cond.left.get();
        const Expression *be = flipped_sides ? cond.left.get() : cond.right.get();
        const ExprSideClass ps = ClassifyExprSide(*pe, probe_binds, build_binds);
        const ExprSideClass bs = ClassifyExprSide(*be, probe_binds, build_binds);
        if ((ps != SIDE_LEFT_ONLY && ps != SIDE_CONST_ONLY) ||
            (bs != SIDE_RIGHT_ONLY && bs != SIDE_CONST_ONLY)) {
            return false;
        }
        ExpressionType cmp = cond.comparison;
        if (flipped_sides) {
            cmp = FlipGpuComparisonType(cmp);
        }
        if (cmp == ExpressionType::COMPARE_EQUAL ||
            cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            ExtractedEquiKey ek;
            ek.probe_expr = pe;
            ek.build_expr = be;
            ek.is_ndf = (cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM);
            equi_keys.push_back(ek);
        } else if (IsOrderOrNeqComparison(cmp)) {
            if (non_equi_count > 0u) {
                return false;
            }
            res_probe_expr = pe;
            res_build_expr = be;
            res_cmp_op = cmp;
            ++non_equi_count;
        } else {
            return false;
        }
    }

    // 2. Inspect `node.join_predicate` (may hold the single residual comparison or extra equi keys).
    if (node.join_predicate != nullptr) {
        std::vector<const Expression *> conjuncts;
        FlattenConjunctionAndExprs(*node.join_predicate, conjuncts);
        for (size_t i = 0u; i < conjuncts.size(); ++i) {
            const Expression *c = conjuncts[i];
            if (!c || c->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
                return false;
            }
            const BoundComparisonExpression &bc = c->Cast<BoundComparisonExpression>();
            if (!bc.left || !bc.right) {
                return false;
            }
            const ExprSideClass ls = ClassifyExprSide(*bc.left, probe_binds, build_binds);
            const ExprSideClass rs = ClassifyExprSide(*bc.right, probe_binds, build_binds);
            const Expression *pe = nullptr;
            const Expression *be = nullptr;
            ExpressionType cmp = bc.GetExpressionType();
            if ((ls == SIDE_LEFT_ONLY || ls == SIDE_CONST_ONLY) && rs == SIDE_RIGHT_ONLY) {
                pe = bc.left.get();
                be = bc.right.get();
            } else if (ls == SIDE_RIGHT_ONLY &&
                       (rs == SIDE_LEFT_ONLY || rs == SIDE_CONST_ONLY)) {
                pe = bc.right.get();
                be = bc.left.get();
                cmp = FlipGpuComparisonType(cmp);
            } else {
                return false;
            }

            if (cmp == ExpressionType::COMPARE_EQUAL ||
                cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                ExtractedEquiKey ek;
                ek.probe_expr = pe;
                ek.build_expr = be;
                ek.is_ndf = (cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM);
                equi_keys.push_back(ek);
            } else if (IsOrderOrNeqComparison(cmp)) {
                if (non_equi_count > 0u) {
                    return false;
                }
                res_probe_expr = pe;
                res_build_expr = be;
                res_cmp_op = cmp;
                ++non_equi_count;
            } else {
                return false;
            }
        }
    }

    if (equi_keys.empty() || equi_keys.size() > TENZZA_AGG_MAX_KEYS ||
        equi_keys.size() > TENZZA_JOIN_MAX_KEYS || non_equi_count != 1u ||
        !res_probe_expr || !res_build_expr) {
        return false;
    }

    // Validate collations and types before executing GPU GROUP BY.
    for (size_t k = 0u; k < equi_keys.size(); ++k) {
        CheckNonBinaryCollationOrThrow(*equi_keys[k].probe_expr);
        CheckNonBinaryCollationOrThrow(*equi_keys[k].build_expr);
        if (equi_keys[k].probe_expr->return_type != equi_keys[k].build_expr->return_type ||
            !IsExtremalGroupKeyType(equi_keys[k].probe_expr->return_type)) {
            return false;
        }
    }
    CheckNonBinaryCollationOrThrow(*res_probe_expr);
    CheckNonBinaryCollationOrThrow(*res_build_expr);
    const LogicalType val_type = res_probe_expr->return_type;
    if (val_type != res_build_expr->return_type || !IsExtremalValueType(val_type)) {
        return false;
    }
    TenzzaDType val_dtype = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(val_type, val_dtype)) {
        return false;
    }
    // If probe carries an active lazy filter_bitmask, ensure the rewritten join stays Core-eligible
    // (MARK, I128 wide registers, or VARCHAR range conditions require Spec, which does not accept
    // an uncompacted probe_fmask). Also bail on MARK + VARCHAR `<>` so build-tuple dedup handles it.
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    if (val_dtype == TENZZA_DTYPE_VARCHAR && is_mark &&
        res_cmp_op == ExpressionType::COMPARE_NOTEQUAL) {
        return false;
    }
    const bool needs_spec_after =
        is_mark || (val_dtype == TENZZA_DTYPE_I128) || (val_dtype == TENZZA_DTYPE_VARCHAR);
    if (probe_src.has_filter_bitmask && needs_spec_after) {
        return false;
    }

    // 3. Evaluate build-side equi keys and residual value column on `build_src`.
    const size_t nk = equi_keys.size();
    DeviceTable agg_in;
    agg_in.row_count = build_src.row_count;
    agg_in.device_id = state.device_id;
    agg_in.columns.reserve(nk + 1u);

    std::vector<LogicalType> eff_key_types;
    eff_key_types.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) {
        DeviceColumn bk =
            EvaluateExprOnGpu(state, build_src, *equi_keys[k].build_expr,
                              ExprLoweringSite::GROUP_BY_KEY);
        const LogicalType &target_ktype = equi_keys[k].probe_expr->return_type;
        if (bk.logical_type != target_ktype) {
            bk = CastColumnOnGpu(state, bk, target_ktype);
        }
        eff_key_types.push_back(bk.logical_type);
        agg_in.columns.push_back(std::move(bk));
    }

    DeviceColumn bv =
        EvaluateExprOnGpu(state, build_src, *res_build_expr, ExprLoweringSite::AGG_INPUT);
    if (bv.logical_type != val_type) {
        bv = CastColumnOnGpu(state, bv, val_type);
    }
    const bool bv_may_have_nulls = (!bv.IsFlat() || bv.has_nulls);
    agg_in.columns.push_back(std::move(bv));

    // For SEMI/ANTI (NEVER MARK!), drop build rows with NULL b_v or NULL non-NDF equi-keys
    // before grouping so groups with only NULL b_v vanish completely.
    bool empty_after_prefilter = false;
    if (!is_mark) {
        DeviceBuffer pre_mask;
        bool has_pre_mask = false;
        auto intersect_not_null = [&](const DeviceColumn &col) {
            if (col.IsFlat() && !col.has_nulls) {
                return;
            }
            DeviceBuffer m = BuildNotNullMaskForColOnGpu(state, col);
            if (!has_pre_mask) {
                pre_mask = std::move(m);
                has_pre_mask = true;
            } else {
                pre_mask = IntersectBitmasksOnGpu(pre_mask, m, agg_in.row_count, state.device_id);
            }
        };
        intersect_not_null(agg_in.columns[nk]);
        for (size_t k = 0u; k < nk; ++k) {
            if (!equi_keys[k].is_ndf) {
                intersect_not_null(agg_in.columns[k]);
            }
        }
        if (has_pre_mask) {
            uint64_t surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, pre_mask, agg_in.row_count, surv)) {
                if (surv == 0ULL) {
                    empty_after_prefilter = true;
                } else if (surv < agg_in.row_count) {
                    agg_in.has_filter_bitmask = true;
                    agg_in.filter_bitmask = std::move(pre_mask);
                    agg_in.has_filter_surviving_count = true;
                    agg_in.filter_surviving_count = surv;
                }
            } else {
                agg_in.has_filter_bitmask = true;
                agg_in.filter_bitmask = std::move(pre_mask);
            }
        }
    }

    // For SEMI/ANTI where build is much larger than probe, build an L2-bounded probe-side Bloom
    // filter on the non-NDF equi-keys and prune non-matching build rows BEFORE GROUP BY reduction.
    // Zero false negatives guarantee exact MIN/MAX(b_v) for every probe-matching key!
    uint64_t post_bloom_ndv_hint = 0ULL;
    const uint64_t eff_build_rows =
        (agg_in.has_filter_bitmask && agg_in.has_filter_surviving_count)
            ? agg_in.filter_surviving_count
            : agg_in.row_count;
    const NativeAnalyticalApiTable &japi = GetNativeAnalyticalApi();
    if (!is_mark && !empty_after_prefilter && !state.disable_specializations &&
        !probe_src.has_filter_bitmask && probe_src.row_count > 0ULL &&
        eff_build_rows >= 262144ULL && eff_build_rows >= probe_src.row_count * 4ULL &&
        japi.join_bloom_build != nullptr && japi.join_bloom_probe_bitmask != nullptr &&
        EvaluateSipPushdownBenefit(hw, probe_src.row_count, eff_build_rows)) {
        bool all_scalar_eq = !equi_keys.empty();
        for (size_t k = 0u; k < nk; ++k) {
            if (equi_keys[k].is_ndf || !IsScalarFixedSipKeyDType(agg_in.columns[k].dtype)) {
                all_scalar_eq = false;
                break;
            }
        }
        if (all_scalar_eq) {
            std::vector<DeviceColumn> pkeys;
            std::vector<TenzzaColumnView> pviews;
            std::vector<TenzzaJoinKeySpec> bkspecs;
            pkeys.reserve(nk);
            pviews.reserve(nk);
            bkspecs.reserve(nk);
            bool pkeys_ok = true;
            for (size_t k = 0u; k < nk; ++k) {
                DeviceColumn pk = EvaluateExprOnGpu(
                    state, probe_src, *equi_keys[k].probe_expr, ExprLoweringSite::JOIN_RESIDUAL);
                if (pk.row_count != probe_src.row_count ||
                    pk.dtype != agg_in.columns[k].dtype) {
                    pkeys_ok = false;
                    break;
                }
                if (JoinNeedsFlatKey(pk, state.device_id, false)) {
                    EnsureFlatOnGpu(pk, state.device_id);
                }
                pviews.push_back(pk.MakeViewAllowIndexed());
                pkeys.push_back(std::move(pk));
                TenzzaJoinKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.build_col_idx = static_cast<uint32_t>(k);
                ks.probe_col_idx = static_cast<uint32_t>(k);
                bkspecs.push_back(ks);
            }
            if (pkeys_ok) {
                TenzzaTableDesc pdesc;
                std::memset(&pdesc, 0, sizeof(pdesc));
                pdesc.num_cols = static_cast<uint32_t>(pviews.size());
                pdesc.row_count = probe_src.row_count;
                pdesc.cols = &pviews[0];
                ScopedSipBloomFilter pbloom;
                if (japi.join_bloom_build(&pdesc, &bkspecs[0], static_cast<uint32_t>(nk),
                                          &pbloom.handle, state.device_id) == TENZZA_JOIN_OK) {
                    pbloom.active = true;
                    state.RecordKernelLaunch(1ULL);
                    if (pbloom.handle.bloom_fp_pct <= 50u) {
                        std::vector<DeviceColumn> bflat(nk);
                        std::vector<TenzzaColumnView> bviews;
                        bviews.reserve(nk);
                        for (size_t k = 0u; k < nk; ++k) {
                            if (JoinNeedsFlatKey(agg_in.columns[k], state.device_id, false)) {
                                bflat[k] = MaterializeStoreRefToFlatOnGpu(agg_in.columns[k],
                                                                          state.device_id);
                                bviews.push_back(bflat[k].MakeViewAllowIndexed());
                            } else {
                                bviews.push_back(agg_in.columns[k].MakeViewAllowIndexed());
                            }
                        }
                        TenzzaTableDesc bdesc;
                        std::memset(&bdesc, 0, sizeof(bdesc));
                        bdesc.num_cols = static_cast<uint32_t>(bviews.size());
                        bdesc.row_count = agg_in.row_count;
                        bdesc.cols = &bviews[0];
                        const uint64_t mw = BitmaskWordCount(agg_in.row_count);
                        DeviceBuffer d_bmask(mw * sizeof(uint64_t), state.device_id);
                        uint64_t bsurv = 0ULL;
                        const uint64_t *d_in_mask =
                            agg_in.has_filter_bitmask ? agg_in.filter_bitmask.As<uint64_t>()
                                                      : nullptr;
                        if (japi.join_bloom_probe_bitmask(
                                &pbloom.handle, &bdesc, &bkspecs[0], static_cast<uint32_t>(nk),
                                d_in_mask, d_bmask.As<uint64_t>(), &bsurv,
                                state.device_id) == TENZZA_JOIN_OK) {
                            state.RecordKernelLaunch(1ULL);
                            if (bsurv == 0ULL) {
                                empty_after_prefilter = true;
                            } else if (bsurv < agg_in.row_count) {
                                agg_in.has_filter_bitmask = true;
                                agg_in.filter_bitmask = std::move(d_bmask);
                                agg_in.has_filter_surviving_count = true;
                                agg_in.filter_surviving_count = bsurv;
                                post_bloom_ndv_hint =
                                    std::min<uint64_t>(bsurv, probe_src.row_count * 2ULL);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Reduce build table via single-pass GPU GROUP BY (K...) computing MIN / MAX(b_v).
    const bool is_neq = (res_cmp_op == ExpressionType::COMPARE_NOTEQUAL);
    const bool need_max_only = (res_cmp_op == ExpressionType::COMPARE_LESSTHAN ||
                                res_cmp_op == ExpressionType::COMPARE_LESSTHANOREQUALTO);
    const bool track_mark_nulls = is_mark && bv_may_have_nulls;

    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    uint64_t out_groups = 0ULL;

    if (!empty_after_prefilter) {
        std::vector<TenzzaAggKeySpec> key_specs(nk);
        for (size_t k = 0u; k < nk; ++k) {
            std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
            key_specs[k].col_idx = static_cast<uint32_t>(k);
        }

        std::vector<TenzzaAggSpec> agg_specs;
        std::vector<LogicalType> agg_types;
        std::vector<TenzzaDType> agg_dtypes;
        std::vector<uint64_t> agg_vcaps;

        auto push_agg = [&](TenzzaAggOpKind op, uint32_t col_idx, const LogicalType &lt,
                            TenzzaDType dt) {
            TenzzaAggSpec as;
            std::memset(&as, 0, sizeof(as));
            as.agg_op = static_cast<int32_t>(op);
            as.value_col_idx = col_idx;
            agg_specs.push_back(as);
            agg_types.push_back(lt);
            agg_dtypes.push_back(dt);
            agg_vcaps.push_back((dt == TENZZA_DTYPE_VARCHAR) ? 4096ULL : 0ULL);
        };

        if (is_neq) {
            push_agg(TENZZA_AGG_OP_MIN, static_cast<uint32_t>(nk), val_type, val_dtype);
            push_agg(TENZZA_AGG_OP_MAX, static_cast<uint32_t>(nk), val_type, val_dtype);
        } else if (need_max_only) {
            push_agg(TENZZA_AGG_OP_MAX, static_cast<uint32_t>(nk), val_type, val_dtype);
        } else {
            push_agg(TENZZA_AGG_OP_MIN, static_cast<uint32_t>(nk), val_type, val_dtype);
        }
        if (track_mark_nulls) {
            push_agg(TENZZA_AGG_OP_COUNT_STAR, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64);
            push_agg(TENZZA_AGG_OP_COUNT, static_cast<uint32_t>(nk), LogicalType::BIGINT,
                     TENZZA_DTYPE_I64);
        }

        DeviceBuffer d_rep_ids;
        TenzzaAggResultDesc res_desc;
        std::memset(&res_desc, 0, sizeof(res_desc));
        GroupedAggExecOptions gopts;
        if (post_bloom_ndv_hint > 0ULL) {
            gopts.estimated_ndv = post_bloom_ndv_hint;
        }
        RunGroupedAggWithRetry(state, agg_in, key_specs, agg_specs, agg_types, agg_dtypes,
                               agg_vcaps, TENZZA_AGG_VARIANT_AUTO, true,
                               post_bloom_ndv_hint > 0ULL ? &gopts : nullptr, d_rep_ids,
                               out_key_cols, out_agg_cols, res_desc);
        out_groups = res_desc.out_num_groups;
    }

    // 5. Assemble reduced build table `red_build` (chain length <= 1 per distinct key K).
    const idx_t synth_build_ti = AllocateDisjointTableIndex(probe_src, build_src);
    DeviceTable red_build;
    red_build.row_count = out_groups;
    red_build.device_id = state.device_id;

    const size_t ext_cnt = is_neq ? 2u : 1u;
    red_build.columns.reserve(nk + ext_cnt + (track_mark_nulls ? 1u : 0u));
    red_build.bindings.reserve(nk + ext_cnt + (track_mark_nulls ? 1u : 0u));

    if (out_groups == 0ULL) {
        for (size_t k = 0u; k < nk; ++k) {
            TenzzaDType kdt = TENZZA_DTYPE_I64;
            TryMapLogicalTypeToBridgeDType(eff_key_types[k], kdt);
            red_build.columns.push_back(
                AllocateDeviceColumn(eff_key_types[k], kdt, 0ULL, 0ULL, true, state.device_id));
            red_build.bindings.push_back(ColumnBinding(synth_build_ti, static_cast<idx_t>(k)));
        }
        for (size_t e = 0u; e < ext_cnt; ++e) {
            red_build.columns.push_back(
                AllocateDeviceColumn(val_type, val_dtype, 0ULL, 0ULL, true, state.device_id));
            red_build.bindings.push_back(
                ColumnBinding(synth_build_ti, static_cast<idx_t>(nk + e)));
        }
    } else {
        for (size_t k = 0u; k < nk; ++k) {
            red_build.columns.push_back(std::move(out_key_cols[k]));
            red_build.bindings.push_back(ColumnBinding(synth_build_ti, static_cast<idx_t>(k)));
        }
        for (size_t e = 0u; e < ext_cnt; ++e) {
            red_build.columns.push_back(std::move(out_agg_cols[e]));
            red_build.bindings.push_back(
                ColumnBinding(synth_build_ti, static_cast<idx_t>(nk + e)));
        }
    }

    bool has_mark_null_col = false;
    ColumnBinding mark_null_bind(synth_build_ti, static_cast<idx_t>(nk + ext_cnt));
    if (track_mark_nulls && out_groups > 0ULL) {
        DeviceColumn null_or_false = BuildMarkNullOrFalseColOnGpu(
            state, out_agg_cols[ext_cnt], out_agg_cols[ext_cnt + 1u]);
        if (null_or_false.has_nulls) {
            red_build.columns.push_back(std::move(null_or_false));
            red_build.bindings.push_back(mark_null_bind);
            has_mark_null_col = true;
        }
    }

    // 6. Prepare probe table (pre-evaluating complex non-bare `p_v` once if safe) and build
    //    synthetic `ExecNode` delegating to standard Core/Spec join execution.
    DeviceTable eff_probe = ShareTable(probe_src);
    unique_ptr<Expression> eff_probe_val_expr;
    bool added_probe_val_col = false;
    if (res_probe_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        eff_probe_val_expr = res_probe_expr->Copy();
    } else if (!probe_src.has_filter_bitmask) {
        DeviceColumn pv_col =
            EvaluateExprOnGpu(state, probe_src, *res_probe_expr, ExprLoweringSite::JOIN_RESIDUAL);
        if (pv_col.logical_type != val_type) {
            pv_col = CastColumnOnGpu(state, pv_col, val_type);
        }
        const idx_t synth_probe_ti = synth_build_ti + 1;
        const ColumnBinding pv_bind(synth_probe_ti, 0);
        eff_probe.columns.push_back(std::move(pv_col));
        eff_probe.bindings.push_back(pv_bind);
        eff_probe_val_expr = make_uniq<BoundColumnRefExpression>(val_type, pv_bind);
        added_probe_val_col = true;
    } else {
        eff_probe_val_expr = res_probe_expr->Copy();
    }

    ExecNode synth_node;
    synth_node.kind = ExecNodeKind::COMPARISON_JOIN;
    synth_node.join_type = node.join_type;
    synth_node.output_bindings = node.output_bindings;
    synth_node.output_types = node.output_types;
    synth_node.left_projection_map = node.left_projection_map;
    synth_node.right_projection_map = node.right_projection_map;
    synth_node.mark_index = node.mark_index;

    const bool has_probe_late_ov =
        (late_override != nullptr) &&
        (flipped_sides
             ? (late_override->orig_rhs != nullptr && late_override->d_rhs_orig_ids != nullptr)
             : (late_override->orig_lhs != nullptr && late_override->d_lhs_orig_ids != nullptr));
    if (added_probe_val_col && !has_probe_late_ov) {
        vector<idx_t> &pmap =
            flipped_sides ? synth_node.right_projection_map : synth_node.left_projection_map;
        if (pmap.empty()) {
            pmap.reserve(probe_src.columns.size());
            for (size_t c = 0u; c < probe_src.columns.size(); ++c) {
                pmap.push_back(static_cast<idx_t>(c));
            }
        }
    }

    synth_node.join_conditions.reserve(nk + 1u);
    for (size_t k = 0u; k < nk; ++k) {
        ExecJoinCondSpec jc;
        jc.comparison = equi_keys[k].is_ndf ? ExpressionType::COMPARE_NOT_DISTINCT_FROM
                                            : ExpressionType::COMPARE_EQUAL;
        unique_ptr<Expression> b_ref = make_uniq<BoundColumnRefExpression>(
            eff_key_types[k], ColumnBinding(synth_build_ti, static_cast<idx_t>(k)));
        unique_ptr<Expression> p_cp = equi_keys[k].probe_expr->Copy();
        if (flipped_sides) {
            jc.left = std::move(b_ref);
            jc.right = std::move(p_cp);
        } else {
            jc.left = std::move(p_cp);
            jc.right = std::move(b_ref);
        }
        synth_node.join_conditions.push_back(std::move(jc));
    }

    const ColumnBinding ext0_bind(synth_build_ti, static_cast<idx_t>(nk));
    const ColumnBinding ext1_bind(synth_build_ti, static_cast<idx_t>(nk + 1u));

    // VARCHAR comparisons lower via string_ops (unsupported in inline residual bytecode), so
    // route VARCHAR range residuals through native Spec `join_conditions` (chain len <= 1) and
    // VARCHAR `<>` on SEMI/ANTI through two chain-len-1 branches OR'd together.
    if (val_dtype == TENZZA_DTYPE_VARCHAR) {
        if (has_mark_null_col) {
            return false;
        }
        if (is_neq && out_groups > 0ULL) {
            std::vector<DisjunctiveBranchPlan> vbranches(2u);
            for (size_t b = 0u; b < 2u; ++b) {
                vbranches[b].pure_equi = false;
                vbranches[b].equi_conds.reserve(nk + 1u);
                for (size_t k = 0u; k < nk; ++k) {
                    ExecJoinCondSpec jc;
                    jc.comparison = synth_node.join_conditions[k].comparison;
                    jc.left = synth_node.join_conditions[k].left->Copy();
                    jc.right = synth_node.join_conditions[k].right->Copy();
                    vbranches[b].equi_conds.push_back(std::move(jc));
                }
                ExecJoinCondSpec rc;
                rc.comparison = ExpressionType::COMPARE_NOTEQUAL;
                unique_ptr<Expression> b_ref = make_uniq<BoundColumnRefExpression>(
                    val_type, (b == 0u) ? ext0_bind : ext1_bind);
                unique_ptr<Expression> p_cp = eff_probe_val_expr->Copy();
                if (flipped_sides) {
                    rc.left = std::move(b_ref);
                    rc.right = std::move(p_cp);
                } else {
                    rc.left = std::move(p_cp);
                    rc.right = std::move(b_ref);
                }
                vbranches[b].equi_conds.push_back(std::move(rc));
            }
            std::vector<const Expression *> no_shared;
            if (flipped_sides) {
                return EvalDisjunctiveSemiAntiOnGpu(
                    state, synth_node, red_build, eff_probe, (join_kind == TENZZA_JOIN_SEMI),
                    true, vbranches, no_shared, late_override, out_table);
            }
            return EvalDisjunctiveSemiAntiOnGpu(
                state, synth_node, eff_probe, red_build, (join_kind == TENZZA_JOIN_SEMI), false,
                vbranches, no_shared, late_override, out_table);
        }
        ExecJoinCondSpec rc;
        rc.comparison = flipped_sides ? FlipGpuComparisonType(res_cmp_op) : res_cmp_op;
        unique_ptr<Expression> b_ref = make_uniq<BoundColumnRefExpression>(val_type, ext0_bind);
        if (flipped_sides) {
            rc.left = std::move(b_ref);
            rc.right = std::move(eff_probe_val_expr);
        } else {
            rc.left = std::move(eff_probe_val_expr);
            rc.right = std::move(b_ref);
        }
        synth_node.join_conditions.push_back(std::move(rc));
    } else {
        unique_ptr<Expression> pred;
        if (is_neq) {
            unique_ptr<BoundComparisonExpression> c0 = make_uniq<BoundComparisonExpression>(
                ExpressionType::COMPARE_NOTEQUAL, eff_probe_val_expr->Copy(),
                make_uniq<BoundColumnRefExpression>(val_type, ext0_bind));
            unique_ptr<BoundComparisonExpression> c1 = make_uniq<BoundComparisonExpression>(
                ExpressionType::COMPARE_NOTEQUAL, std::move(eff_probe_val_expr),
                make_uniq<BoundColumnRefExpression>(val_type, ext1_bind));
            unique_ptr<BoundConjunctionExpression> disj =
                make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            disj->children.push_back(std::move(c0));
            disj->children.push_back(std::move(c1));
            if (has_mark_null_col) {
                disj->children.push_back(
                    make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, mark_null_bind));
            }
            pred = std::move(disj);
        } else {
            unique_ptr<BoundComparisonExpression> cmp = make_uniq<BoundComparisonExpression>(
                res_cmp_op, std::move(eff_probe_val_expr),
                make_uniq<BoundColumnRefExpression>(val_type, ext0_bind));
            if (has_mark_null_col) {
                unique_ptr<BoundConjunctionExpression> disj =
                    make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
                disj->children.push_back(std::move(cmp));
                disj->children.push_back(
                    make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, mark_null_bind));
                pred = std::move(disj);
            } else {
                pred = std::move(cmp);
            }
        }
        synth_node.join_predicate = std::move(pred);
    }

    ScopedJoinRewriteGuard guard;
    if (flipped_sides) {
        out_table = ExecuteJoinOnTables(state, synth_node, red_build, eff_probe, late_override);
    } else {
        out_table = ExecuteJoinOnTables(state, synth_node, eff_probe, red_build, late_override);
    }
    return true;
}

// ============================================================================
// Deliverable 1B: General Build-Tuple Deduplication for Multi-Term Residual
// SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK Joins
// ============================================================================

bool TryExecuteSemiAntiBuildTupleDedup(ExecRuntimeState &state, const ExecNode &node,
                                       const DeviceTable &lhs_table,
                                       const DeviceTable &rhs_table,
                                       TenzzaJoinKind join_kind, bool flipped_sides,
                                       const LateProbePayloadOverride *late_override,
                                       DeviceTable &out_table) {
    if (join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI &&
        join_kind != TENZZA_JOIN_MARK) {
        return false;
    }
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table;
    const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    if (build_src.row_count < 32768ULL || probe_src.row_count == 0ULL ||
        build_src.has_filter_bitmask) {
        return false;
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    if (!ShouldUseResidualJoinBuildGroupRewrite(hw, build_src.row_count, probe_src.row_count)) {
        return false;
    }

    bool has_residual = (node.join_predicate != nullptr);
    for (size_t k = 0u; !has_residual && k < node.join_conditions.size(); ++k) {
        const ExpressionType cmp = node.join_conditions[k].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL &&
            cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            has_residual = true;
        }
    }
    if (!has_residual) {
        return false;
    }

    std::unordered_set<uint64_t> ref_binds;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const Expression *be =
            flipped_sides ? node.join_conditions[k].left.get() : node.join_conditions[k].right.get();
        if (!be || !CollectJoinColRefBindings(*be, ref_binds)) {
            return false;
        }
    }
    if (node.join_predicate != nullptr &&
        !CollectJoinColRefBindings(*node.join_predicate, ref_binds)) {
        return false;
    }

    DeviceTable slim_build;
    slim_build.row_count = build_src.row_count;
    slim_build.device_id = build_src.device_id;
    std::vector<idx_t> key_indices;
    for (size_t c = 0u; c < build_src.bindings.size() && c < build_src.columns.size(); ++c) {
        if (ref_binds.count(PackBindingKey(build_src.bindings[c])) == 0u) {
            continue;
        }
        const LogicalTypeId tid = build_src.columns[c].logical_type.id();
        if (tid == LogicalTypeId::SQLNULL || build_src.columns[c].IsNativeNested()) {
            return false;
        }
        key_indices.push_back(static_cast<idx_t>(slim_build.columns.size()));
        slim_build.bindings.push_back(build_src.bindings[c]);
        slim_build.columns.push_back(ShareColumn(build_src.columns[c]));
    }
    if (slim_build.columns.empty()) {
        return false;
    }

    DeviceTable dedup_build = DeduplicateTableOnGpu(state, slim_build, key_indices);
    ScopedJoinRewriteGuard guard;
    if (flipped_sides) {
        out_table = ExecuteJoinOnTables(state, node, dedup_build, probe_src, late_override);
    } else {
        out_table = ExecuteJoinOnTables(state, node, probe_src, dedup_build, late_override);
    }
    return true;
}

// ============================================================================
// Deliverable 2: Disjunctive OR Equi-Join Decomposition (O(P + B) Hash Branches)
// ============================================================================

// Builds a SQL 3-valued expression evaluating to TRUE iff `expr` is NOT TRUE (i.e. FALSE or NULL).
// Supports all standard comparison expressions and AND conjunctions without introducing subqueries.
unique_ptr<Expression> TryMakeNotTrueExpr(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            unique_ptr<BoundConjunctionExpression> disj =
                make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (!conj.children[i]) return nullptr;
                unique_ptr<Expression> sub = TryMakeNotTrueExpr(*conj.children[i]);
                if (!sub) return nullptr;
                disj->children.push_back(std::move(sub));
            }
            return std::move(disj);
        }
        return nullptr;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        return nullptr;
    }
    const BoundComparisonExpression &bc = expr.Cast<BoundComparisonExpression>();
    if (!bc.left || !bc.right) {
        return nullptr;
    }
    const ExpressionType cmp = bc.GetExpressionType();
    if (cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        return make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_DISTINCT_FROM, bc.left->Copy(), bc.right->Copy());
    }
    if (cmp == ExpressionType::COMPARE_DISTINCT_FROM) {
        return make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_NOT_DISTINCT_FROM, bc.left->Copy(), bc.right->Copy());
    }
    ExpressionType neg_cmp = ExpressionType::INVALID;
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:
        neg_cmp = ExpressionType::COMPARE_NOTEQUAL;
        break;
    case ExpressionType::COMPARE_NOTEQUAL:
        neg_cmp = ExpressionType::COMPARE_EQUAL;
        break;
    case ExpressionType::COMPARE_LESSTHAN:
        neg_cmp = ExpressionType::COMPARE_GREATERTHANOREQUALTO;
        break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        neg_cmp = ExpressionType::COMPARE_GREATERTHAN;
        break;
    case ExpressionType::COMPARE_GREATERTHAN:
        neg_cmp = ExpressionType::COMPARE_LESSTHANOREQUALTO;
        break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        neg_cmp = ExpressionType::COMPARE_LESSTHAN;
        break;
    default:
        return nullptr;
    }
    unique_ptr<BoundOperatorExpression> l_null = make_uniq<BoundOperatorExpression>(
        ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
    l_null->children.push_back(bc.left->Copy());
    unique_ptr<BoundOperatorExpression> r_null = make_uniq<BoundOperatorExpression>(
        ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
    r_null->children.push_back(bc.right->Copy());
    unique_ptr<BoundComparisonExpression> neg =
        make_uniq<BoundComparisonExpression>(neg_cmp, bc.left->Copy(), bc.right->Copy());

    unique_ptr<BoundConjunctionExpression> disj =
        make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
    disj->children.push_back(std::move(l_null));
    disj->children.push_back(std::move(r_null));
    disj->children.push_back(std::move(neg));
    return std::move(disj);
}

unique_ptr<Expression> BuildConjunctionFromList(std::vector<unique_ptr<Expression> > &terms) {
    if (terms.empty()) {
        return nullptr;
    }
    if (terms.size() == 1u) {
        return std::move(terms[0]);
    }
    unique_ptr<BoundConjunctionExpression> conj =
        make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (size_t i = 0u; i < terms.size(); ++i) {
        conj->children.push_back(std::move(terms[i]));
    }
    return std::move(conj);
}

bool ParseDisjunctiveEquiBranches(const Expression &predicate,
                                  const std::unordered_set<uint64_t> &lhs_binds,
                                  const std::unordered_set<uint64_t> &rhs_binds,
                                  bool allow_shared_and,
                                  std::vector<DisjunctiveBranchPlan> &branches_out,
                                  std::vector<const Expression *> &shared_and_out) {
    branches_out.clear();
    shared_and_out.clear();

    std::vector<const Expression *> top_and;
    FlattenConjunctionAndExprs(predicate, top_and);
    const Expression *or_expr = nullptr;
    for (size_t i = 0u; i < top_and.size(); ++i) {
        const Expression *e = top_and[i];
        if (!e) return false;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
            e->Cast<BoundConjunctionExpression>().GetExpressionType() ==
                ExpressionType::CONJUNCTION_OR) {
            if (or_expr != nullptr) {
                return false;
            }
            or_expr = e;
        } else {
            if (!allow_shared_and) {
                return false;
            }
            shared_and_out.push_back(e);
        }
    }
    if (or_expr == nullptr) {
        return false;
    }

    std::vector<const Expression *> raw_branches;
    FlattenConjunctionOrExprs(*or_expr, raw_branches);
    if (raw_branches.size() < 2u || raw_branches.size() > 4u) {
        return false;
    }

    branches_out.resize(raw_branches.size());
    for (size_t b = 0u; b < raw_branches.size(); ++b) {
        if (!raw_branches[b]) return false;
        DisjunctiveBranchPlan &bp = branches_out[b];
        std::vector<const Expression *> conjs;
        FlattenConjunctionAndExprs(*raw_branches[b], conjs);
        if (conjs.empty()) return false;
        for (size_t c = 0u; c < conjs.size(); ++c) {
            const Expression *ce = conjs[c];
            if (!ce || ce->IsVolatile() || ce->HasSubquery() || ExprContainsErrorFunction(*ce)) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*ce);
            bp.all_conjuncts.push_back(ce);
            bool added_equi = false;
            if (ce->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
                const BoundComparisonExpression &bc = ce->Cast<BoundComparisonExpression>();
                const ExpressionType cmp = bc.GetExpressionType();
                if ((cmp == ExpressionType::COMPARE_EQUAL ||
                     cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) &&
                    bc.left && bc.right) {
                    const ExprSideClass ls = ClassifyExprSide(*bc.left, lhs_binds, rhs_binds);
                    const ExprSideClass rs = ClassifyExprSide(*bc.right, lhs_binds, rhs_binds);
                    if ((ls == SIDE_LEFT_ONLY || ls == SIDE_CONST_ONLY) &&
                        (rs == SIDE_RIGHT_ONLY || rs == SIDE_CONST_ONLY) &&
                        (ls == SIDE_LEFT_ONLY || rs == SIDE_RIGHT_ONLY)) {
                        ExecJoinCondSpec jc;
                        jc.comparison = cmp;
                        jc.left = bc.left->Copy();
                        jc.right = bc.right->Copy();
                        bp.equi_conds.push_back(std::move(jc));
                        added_equi = true;
                    } else if ((ls == SIDE_RIGHT_ONLY || ls == SIDE_CONST_ONLY) &&
                               (rs == SIDE_LEFT_ONLY || rs == SIDE_CONST_ONLY) &&
                               (ls == SIDE_RIGHT_ONLY || rs == SIDE_LEFT_ONLY)) {
                        ExecJoinCondSpec jc;
                        jc.comparison = cmp;
                        jc.left = bc.right->Copy();
                        jc.right = bc.left->Copy();
                        bp.equi_conds.push_back(std::move(jc));
                        added_equi = true;
                    }
                }
            }
            if (!added_equi) {
                bp.extra_preds.push_back(ce);
                bp.pure_equi = false;
            }
        }
        if (bp.equi_conds.empty() || bp.equi_conds.size() > TENZZA_JOIN_MAX_KEYS) {
            return false;
        }
    }
    return true;
}

bool EvalDisjunctiveSemiAntiOnGpu(ExecRuntimeState &state, const ExecNode &node,
                                  const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                  bool is_semi, bool flipped_sides,
                                  const std::vector<DisjunctiveBranchPlan> &branches,
                                  const std::vector<const Expression *> &shared_and,
                                  const LateProbePayloadOverride *late_override,
                                  DeviceTable &out_table) {
    const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table;
    const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    const uint64_t probe_rows = probe_src.row_count;
    if (probe_rows == 0ULL || build_src.row_count == 0ULL) {
        return false;
    }

    const idx_t rid_ti = AllocateDisjointTableIndex(lhs_table, rhs_table);
    const ColumnBinding rid_bind(rid_ti, 0);

    DeviceBuffer union_mask;
    bool has_union_mask = false;
    bool matched_all = false;

    for (size_t b = 0u; b < branches.size(); ++b) {
        const DisjunctiveBranchPlan &bp = branches[b];
        ExecNode br_node;
        br_node.kind = ExecNodeKind::COMPARISON_JOIN;
        br_node.join_type = flipped_sides ? JoinType::RIGHT_SEMI : JoinType::SEMI;
        br_node.join_conditions.reserve(bp.equi_conds.size());
        for (size_t k = 0u; k < bp.equi_conds.size(); ++k) {
            ExecJoinCondSpec jc;
            jc.comparison = bp.equi_conds[k].comparison;
            jc.left = bp.equi_conds[k].left->Copy();
            jc.right = bp.equi_conds[k].right->Copy();
            br_node.join_conditions.push_back(std::move(jc));
        }
        std::vector<unique_ptr<Expression> > pred_terms;
        for (size_t p = 0u; p < bp.extra_preds.size(); ++p) {
            pred_terms.push_back(bp.extra_preds[p]->Copy());
        }
        for (size_t p = 0u; p < shared_and.size(); ++p) {
            pred_terms.push_back(shared_and[p]->Copy());
        }
        br_node.join_predicate = BuildConjunctionFromList(pred_terms);

        // Attach a synthetic row-ID column as the sole projected output so even if a branch
        // routes to Spec (materialized row IDs instead of BITMASK_OUT), we recover exact mask.
        DeviceTable probe_work = ShareTable(probe_src);
        DeviceColumn rid_col;
        rid_col.logical_type = LogicalType::INTEGER;
        rid_col.dtype = TENZZA_DTYPE_I32;
        rid_col.row_count = probe_rows;
        rid_col.device_id = state.device_id;
        rid_col.has_nulls = false;
        rid_col.data = MakeArangeI32OnGpu(0LL, probe_rows, state.device_id);
        const idx_t rid_col_idx = static_cast<idx_t>(probe_work.columns.size());
        probe_work.columns.push_back(std::move(rid_col));
        probe_work.bindings.push_back(rid_bind);

        // If probe carries an active lazy bitmask and this branch cannot consume a direct
        // Core probe_fmask (extra predicates, shared_and, Spec variant, non-bare keys, etc.),
        // compact after attaching original row IDs so `rid_col` still maps back to `[0..probe_rows-1]`.
        const bool compacted_branch_probe =
            probe_work.has_filter_bitmask &&
            (!bp.pure_equi || !shared_and.empty() ||
             !CanDirectCoreProbeFilterMask(br_node, flipped_sides ? 1u : 0u, state.forced_variant));
        if (compacted_branch_probe) {
            EnsureCompactedOnGpu(probe_work, state.device_id);
            if (probe_work.row_count == 0ULL) {
                continue;
            }
        }

        if (flipped_sides) {
            br_node.right_projection_map.push_back(rid_col_idx);
        } else {
            br_node.left_projection_map.push_back(rid_col_idx);
        }
        br_node.output_bindings.push_back(rid_bind);
        br_node.output_types.push_back(LogicalType::INTEGER);

        DeviceTable br_res;
        {
            ScopedJoinRewriteGuard guard;
            if (flipped_sides) {
                br_res = ExecuteJoinOnTables(state, br_node, build_src, probe_work);
            } else {
                br_res = ExecuteJoinOnTables(state, br_node, probe_work, build_src);
            }
        }

        if (br_res.row_count == 0ULL) {
            continue;
        }
        DeviceBuffer br_mask;
        if (!compacted_branch_probe && br_res.has_filter_bitmask) {
            br_mask = std::move(br_res.filter_bitmask);
        } else if (!compacted_branch_probe && br_res.row_count == probe_rows) {
            matched_all = true;
            break;
        } else {
            if (br_res.has_filter_bitmask) {
                EnsureCompactedOnGpu(br_res, state.device_id);
                if (br_res.row_count == 0ULL) {
                    continue;
                }
            }
            // Materialized surviving original probe row IDs in `br_res.columns[0]`.
            EnsureFlatOnGpu(br_res.columns[0], state.device_id);
            DeviceColumn ones = MakeConstantColumnOnGpu(
                Value::BOOLEAN(true), LogicalType::BOOLEAN, br_res.row_count, state.device_id);
            DeviceColumn dense_bool;
            if (!TryScatterBoolMaskOnGpu(ones, br_res.columns[0].data.As<uint32_t>(),
                                         br_res.row_count, probe_rows, state.device_id,
                                         dense_bool)) {
                return false;
            }
            br_mask = PackBoolColumnToBitmaskOnGpu(dense_bool, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }

        if (!has_union_mask) {
            union_mask = std::move(br_mask);
            has_union_mask = true;
        } else {
            union_mask = BuildValidityBitmaskOrOnGpu(state, union_mask, br_mask, probe_rows);
        }
    }

    const vector<idx_t> &probe_pmap =
        flipped_sides ? node.right_projection_map : node.left_projection_map;
    const bool has_probe_late_ov =
        (late_override != nullptr) &&
        (flipped_sides ? (late_override->orig_rhs != nullptr && late_override->d_rhs_orig_ids != nullptr)
                       : (late_override->orig_lhs != nullptr && late_override->d_lhs_orig_ids != nullptr));

    // Handle short-circuit all-matched or none-matched cases cleanly.
    if (matched_all) {
        if (!is_semi) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        if (has_probe_late_ov) {
            const DeviceTable &orig_p =
                flipped_sides ? *late_override->orig_rhs : *late_override->orig_lhs;
            const DeviceBuffer &orig_ids =
                flipped_sides ? *late_override->d_rhs_orig_ids : *late_override->d_lhs_orig_ids;
            DeviceTable out;
            out.row_count = probe_rows;
            out.device_id = state.device_id;
            out.bindings = node.output_bindings;
            AppendProjectedGatheredColsLocal(orig_p, probe_pmap, orig_ids.As<int32_t>(),
                                             probe_rows, state.device_id, out);
            out_table = std::move(out);
            return true;
        }
        DeviceTable out;
        out.row_count = probe_rows;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(probe_src, probe_pmap, state.device_id, out);
        ShareFilterBitmaskMeta(probe_src, out);
        out_table = std::move(out);
        return true;
    }

    if (!has_union_mask) {
        if (is_semi) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        if (has_probe_late_ov) {
            const DeviceTable &orig_p =
                flipped_sides ? *late_override->orig_rhs : *late_override->orig_lhs;
            const DeviceBuffer &orig_ids =
                flipped_sides ? *late_override->d_rhs_orig_ids : *late_override->d_lhs_orig_ids;
            DeviceTable out;
            out.row_count = probe_rows;
            out.device_id = state.device_id;
            out.bindings = node.output_bindings;
            AppendProjectedGatheredColsLocal(orig_p, probe_pmap, orig_ids.As<int32_t>(),
                                             probe_rows, state.device_id, out);
            out_table = std::move(out);
            return true;
        }
        DeviceTable out;
        out.row_count = probe_rows;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(probe_src, probe_pmap, state.device_id, out);
        ShareFilterBitmaskMeta(probe_src, out);
        out_table = std::move(out);
        return true;
    }

    DeviceBuffer final_mask;
    if (is_semi) {
        final_mask = probe_src.has_filter_bitmask
                         ? IntersectBitmasksOnGpu(union_mask, probe_src.filter_bitmask,
                                                  probe_rows, state.device_id)
                         : std::move(union_mask);
    } else {
        DeviceBuffer inv = BuildValidityBitmaskNotOnGpu(state, union_mask, probe_rows);
        final_mask = probe_src.has_filter_bitmask
                         ? IntersectBitmasksOnGpu(inv, probe_src.filter_bitmask, probe_rows,
                                                  state.device_id)
                         : std::move(inv);
    }

    uint64_t surv_n = 0ULL;
    if (!TryCountBitmaskSetBitsOnGpu(state, final_mask, probe_rows, surv_n)) {
        // Fallback count via select_nonzero if needed.
        DeviceBuffer tmp_ids(probe_rows * sizeof(uint32_t), state.device_id);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(nullptr, final_mask.As<uint64_t>(), probe_rows,
                                            tmp_ids.As<uint32_t>(), &surv_n, state.device_id),
                        "JoinAlgebraicRewrite:semi_anti_count");
        state.RecordKernelLaunch(1ULL);
    }
    if (surv_n == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    if (has_probe_late_ov) {
        DeviceBuffer d_sel_ids(probe_rows * sizeof(uint32_t), state.device_id);
        uint64_t sel_n = 0ULL;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(nullptr, final_mask.As<uint64_t>(), probe_rows,
                                            d_sel_ids.As<uint32_t>(), &sel_n, state.device_id),
                        "JoinAlgebraicRewrite:semi_anti_select");
        state.RecordKernelLaunch(1ULL);
        const DeviceTable &orig_p =
            flipped_sides ? *late_override->orig_rhs : *late_override->orig_lhs;
        const DeviceBuffer &orig_ids =
            flipped_sides ? *late_override->d_rhs_orig_ids : *late_override->d_lhs_orig_ids;
        const uint64_t orig_comp_rows =
            flipped_sides ? late_override->rhs_compacted_rows : late_override->lhs_compacted_rows;
        DeviceBuffer d_mapped = MapRowIdsNoNullOnGpu(
            state, orig_ids, orig_comp_rows, d_sel_ids.As<int32_t>(), sel_n);
        DeviceTable out;
        out.row_count = sel_n;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedGatheredColsLocal(orig_p, probe_pmap, d_mapped.As<int32_t>(), sel_n,
                                         state.device_id, out);
        out_table = std::move(out);
        return true;
    }

    DeviceTable out;
    out.row_count = probe_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    AppendProjectedClonedCols(probe_src, probe_pmap, state.device_id, out);
    if (surv_n < probe_rows) {
        out.has_filter_bitmask = true;
        out.filter_bitmask = std::move(final_mask);
        out.has_filter_surviving_count = true;
        out.filter_surviving_count = surv_n;
    }
    out_table = std::move(out);
    return true;
}

bool TryExecuteDisjunctiveEquiJoinRewrite(ExecRuntimeState &state, const ExecNode &node,
                                         const DeviceTable &lhs_table,
                                         const DeviceTable &rhs_table,
                                         TenzzaJoinKind join_kind, bool flipped_sides,
                                         const LateProbePayloadOverride *late_override,
                                         DeviceTable &out_table) {
    if (!node.join_conditions.empty() || !node.join_predicate) {
        return false;
    }
    if (lhs_table.row_count == 0ULL || rhs_table.row_count == 0ULL) {
        return false;
    }
    const bool is_semi_anti = (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI);
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    const bool is_inner_or_outer =
        (node.join_type == JoinType::INNER || node.join_type == JoinType::LEFT ||
         node.join_type == JoinType::RIGHT);
    if (!is_semi_anti && !is_mark && !is_inner_or_outer) {
        return false;
    }
    if (is_inner_or_outer && (lhs_table.has_filter_bitmask || rhs_table.has_filter_bitmask)) {
        return false;
    }
    if (is_mark && rhs_table.has_filter_bitmask) {
        return false;
    }

    std::unordered_set<uint64_t> lhs_binds;
    std::unordered_set<uint64_t> rhs_binds;
    if (!BuildDisjointBindingSets(lhs_table, rhs_table, lhs_binds, rhs_binds)) {
        return false;
    }

    std::vector<DisjunctiveBranchPlan> branches;
    std::vector<const Expression *> shared_and;
    if (!ParseDisjunctiveEquiBranches(*node.join_predicate, lhs_binds, rhs_binds, !is_mark,
                                      branches, shared_and)) {
        return false;
    }

    // 1. SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI: O(P + B) hash-branch bitmask union (+ NOT).
    if (is_semi_anti) {
        return EvalDisjunctiveSemiAntiOnGpu(state, node, lhs_table, rhs_table,
                                            join_kind == TENZZA_JOIN_SEMI, flipped_sides,
                                            branches, shared_and, late_override, out_table);
    }

    // 2. MARK: 3-valued OR is associative & commutative across build rows and OR branches!
    //    MARK(B_0 OR ... OR B_{M-1}) == MARK(B_0) OR ... OR MARK(B_{M-1}).
    if (is_mark) {
        if (lhs_table.has_filter_bitmask) {
            return false;
        }
        DeviceColumn acc_mark;
        bool has_acc = false;
        for (size_t b = 0u; b < branches.size(); ++b) {
            const DisjunctiveBranchPlan &bp = branches[b];
            ExecNode br_node;
            br_node.kind = ExecNodeKind::COMPARISON_JOIN;
            br_node.join_type = JoinType::MARK;
            br_node.mark_index = node.mark_index;
            br_node.output_bindings = node.output_bindings;
            br_node.output_types = node.output_types;
            br_node.left_projection_map = node.left_projection_map;
            br_node.join_conditions.reserve(bp.equi_conds.size());
            for (size_t k = 0u; k < bp.equi_conds.size(); ++k) {
                ExecJoinCondSpec jc;
                jc.comparison = bp.equi_conds[k].comparison;
                jc.left = bp.equi_conds[k].left->Copy();
                jc.right = bp.equi_conds[k].right->Copy();
                br_node.join_conditions.push_back(std::move(jc));
            }
            std::vector<unique_ptr<Expression> > pred_terms;
            for (size_t p = 0u; p < bp.extra_preds.size(); ++p) {
                pred_terms.push_back(bp.extra_preds[p]->Copy());
            }
            br_node.join_predicate = BuildConjunctionFromList(pred_terms);

            DeviceTable br_res;
            {
                ScopedJoinRewriteGuard guard;
                br_res = ExecuteJoinOnTables(state, br_node, lhs_table, rhs_table);
            }
            if (br_res.columns.empty()) {
                return false;
            }
            DeviceColumn &bm = br_res.columns.back();
            if (!has_acc) {
                acc_mark = std::move(bm);
                has_acc = true;
            } else {
                acc_mark = CombineMarkBoolOrOnGpu(state, acc_mark, bm);
            }
        }
        DeviceTable out;
        out.row_count = lhs_table.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out);
        ShareFilterBitmaskMeta(lhs_table, out);
        out.columns.push_back(std::move(acc_mark));
        out_table = std::move(out);
        return true;
    }

    // 3. INNER / LEFT / RIGHT: disjoint hash-join branches with exact NULL-safe deduplication!
    //    Branch i executes: B_i AND NOT_TRUE(B_0) AND ... AND NOT_TRUE(B_{i-1}) [AND shared_and].
    std::vector<unique_ptr<Expression> > not_true_prior(branches.size());
    for (size_t b = 0u; b + 1u < branches.size(); ++b) {
        const DisjunctiveBranchPlan &bp = branches[b];
        if (bp.all_conjuncts.size() == 1u) {
            not_true_prior[b] = TryMakeNotTrueExpr(*bp.all_conjuncts[0]);
        } else {
            unique_ptr<BoundConjunctionExpression> disj =
                make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            for (size_t c = 0u; c < bp.all_conjuncts.size(); ++c) {
                unique_ptr<Expression> sub = TryMakeNotTrueExpr(*bp.all_conjuncts[c]);
                if (!sub) {
                    return false;
                }
                disj->children.push_back(std::move(sub));
            }
            not_true_prior[b] = std::move(disj);
        }
        if (!not_true_prior[b]) {
            return false;
        }
    }

    std::vector<DeviceTable> parts;
    parts.reserve(branches.size() + 1u);
    for (size_t b = 0u; b < branches.size(); ++b) {
        const DisjunctiveBranchPlan &bp = branches[b];
        ExecNode br_node;
        br_node.kind = ExecNodeKind::COMPARISON_JOIN;
        br_node.join_type = JoinType::INNER;
        br_node.output_bindings = node.output_bindings;
        br_node.output_types = node.output_types;
        br_node.left_projection_map = node.left_projection_map;
        br_node.right_projection_map = node.right_projection_map;
        br_node.join_conditions.reserve(bp.equi_conds.size());
        for (size_t k = 0u; k < bp.equi_conds.size(); ++k) {
            ExecJoinCondSpec jc;
            jc.comparison = bp.equi_conds[k].comparison;
            jc.left = bp.equi_conds[k].left->Copy();
            jc.right = bp.equi_conds[k].right->Copy();
            br_node.join_conditions.push_back(std::move(jc));
        }
        std::vector<unique_ptr<Expression> > pred_terms;
        for (size_t p = 0u; p < bp.extra_preds.size(); ++p) {
            pred_terms.push_back(bp.extra_preds[p]->Copy());
        }
        for (size_t p = 0u; p < shared_and.size(); ++p) {
            pred_terms.push_back(shared_and[p]->Copy());
        }
        for (size_t prev = 0u; prev < b; ++prev) {
            pred_terms.push_back(not_true_prior[prev]->Copy());
        }
        br_node.join_predicate = BuildConjunctionFromList(pred_terms);

        DeviceTable br_res;
        {
            ScopedJoinRewriteGuard guard;
            br_res = ExecuteJoinOnTables(state, br_node, lhs_table, rhs_table, late_override);
        }
        EnsureCompactedOnGpu(br_res, state.device_id);
        if (br_res.row_count > 0ULL) {
            parts.push_back(std::move(br_res));
        }
    }

    // For LEFT or RIGHT outer join, append unmatched outer rows via O(P + B) disjunctive ANTI.
    if (node.join_type == JoinType::LEFT || node.join_type == JoinType::RIGHT) {
        const bool is_right = (node.join_type == JoinType::RIGHT);
        const DeviceTable &eff_outer_tbl =
            is_right ? ((late_override != nullptr && late_override->orig_rhs != nullptr)
                            ? *late_override->orig_rhs
                            : rhs_table)
                     : ((late_override != nullptr && late_override->orig_lhs != nullptr)
                            ? *late_override->orig_lhs
                            : lhs_table);
        const vector<idx_t> &outer_pmap =
            is_right ? node.right_projection_map : node.left_projection_map;
        const size_t outer_out_cnt =
            outer_pmap.empty() ? eff_outer_tbl.columns.size() : outer_pmap.size();
        if (outer_out_cnt > node.output_types.size()) {
            return false;
        }
        const size_t null_pad_cnt = node.output_types.size() - outer_out_cnt;

        ExecNode anti_node;
        anti_node.kind = ExecNodeKind::ANY_JOIN;
        anti_node.join_type = is_right ? JoinType::RIGHT_ANTI : JoinType::ANTI;
        anti_node.left_projection_map = node.left_projection_map;
        anti_node.right_projection_map = node.right_projection_map;
        if (is_right) {
            for (size_t c = null_pad_cnt; c < node.output_types.size(); ++c) {
                anti_node.output_types.push_back(node.output_types[c]);
                anti_node.output_bindings.push_back(node.output_bindings[c]);
            }
        } else {
            for (size_t c = 0u; c < outer_out_cnt; ++c) {
                anti_node.output_types.push_back(node.output_types[c]);
                anti_node.output_bindings.push_back(node.output_bindings[c]);
            }
        }

        DeviceTable unm_outer;
        if (!EvalDisjunctiveSemiAntiOnGpu(state, anti_node, lhs_table, rhs_table, false, is_right,
                                          branches, shared_and, late_override, unm_outer)) {
            return false;
        }
        EnsureCompactedOnGpu(unm_outer, state.device_id);
        if (unm_outer.row_count > 0ULL) {
            DeviceTable padded;
            padded.row_count = unm_outer.row_count;
            padded.device_id = state.device_id;
            padded.bindings = node.output_bindings;
            padded.columns.reserve(node.output_types.size());
            if (is_right) {
                for (size_t c = 0u; c < null_pad_cnt; ++c) {
                    padded.columns.push_back(MakeAllNullColumnOnGpu(
                        node.output_types[c], unm_outer.row_count, state.device_id));
                }
                for (size_t c = 0u; c < unm_outer.columns.size(); ++c) {
                    padded.columns.push_back(std::move(unm_outer.columns[c]));
                }
            } else {
                for (size_t c = 0u; c < unm_outer.columns.size(); ++c) {
                    padded.columns.push_back(std::move(unm_outer.columns[c]));
                }
                for (size_t c = outer_out_cnt; c < node.output_types.size(); ++c) {
                    padded.columns.push_back(MakeAllNullColumnOnGpu(
                        node.output_types[c], unm_outer.row_count, state.device_id));
                }
            }
            parts.push_back(std::move(padded));
        }
    }

    if (parts.empty()) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }
    if (parts.size() == 1u) {
        parts[0].bindings = node.output_bindings;
        out_table = std::move(parts[0]);
        return true;
    }
    out_table = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
    return true;
}

} // namespace

bool TryExecuteJoinAlgebraicRewrite(ExecRuntimeState &state, const ExecNode &node,
                                    const DeviceTable &lhs_table,
                                    const DeviceTable &rhs_table,
                                    const LateProbePayloadOverride *late_override,
                                    DeviceTable &out_table) {
    if (g_join_algebraic_rewrite_depth > 0) {
        return false;
    }
    int32_t forced_hint = TENZZA_JOIN_VARIANT_AUTO;
    if (TryParseForcedJoinVariant(state.forced_variant, forced_hint)) {
        return false;
    }

    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER;
    bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides)) {
        return false;
    }

    // 1. Disjunctive OR equi-join decomposition (ANY_JOIN / join_conditions empty).
    if (node.join_conditions.empty() && node.join_predicate != nullptr) {
        if (TryExecuteDisjunctiveEquiJoinRewrite(state, node, lhs_table, rhs_table, join_kind,
                                                 flipped_sides, late_override, out_table)) {
            return true;
        }
    }

    // 2. Algebraic Extremal / Distinct-2 build reduction for single-comparison residual
    //    SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI / MARK joins.
    if (TryExecuteSemiAntiMarkExtremalRewrite(state, node, lhs_table, rhs_table, join_kind,
                                              flipped_sides, late_override, out_table)) {
        return true;
    }

    // 3. General build-tuple deduplication for multi-term residual SEMI / ANTI / MARK joins.
    if (TryExecuteSemiAntiBuildTupleDedup(state, node, lhs_table, rhs_table, join_kind,
                                          flipped_sides, late_override, out_table)) {
        return true;
    }

    return false;
}

namespace {

bool IsCountStarOnlyUngroupedAgg(const ExecNode &agg_node) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || !agg_node.groups.empty() || agg_node.has_extended_aggs ||
        agg_node.has_grouping_sets || agg_node.has_agg_filters || agg_node.expressions.empty()) {
        return false;
    }
    for (size_t i = 0u; i < agg_node.expressions.size(); ++i) {
        if (!agg_node.expressions[i] ||
            agg_node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ag =
            agg_node.expressions[i]->Cast<BoundAggregateExpression>();
        if (StringUtil::Lower(ag.function.name) != "count_star" || !ag.children.empty() ||
            ag.IsDistinct() || ag.filter != nullptr || ag.order_bys != nullptr) {
            return false;
        }
    }
    return true;
}

bool IsTrivialPassThroughProjForCountStar(const ExecNode &proj) {
    if (proj.kind != ExecNodeKind::PROJECTION || proj.children.size() != 1u || !proj.children[0]) {
        return false;
    }
    for (size_t i = 0u; i < proj.expressions.size(); ++i) {
        if (!proj.expressions[i] || proj.expressions[i]->IsVolatile() ||
            proj.expressions[i]->HasSubquery() ||
            ExprContainsErrorFunction(*proj.expressions[i])) {
            return false;
        }
    }
    return true;
}

DeviceTable BuildCountStarResultTable(ExecRuntimeState &state, const ExecNode &agg_node,
                                      int64_t count_val) {
    DeviceTable out;
    out.row_count = 1ULL;
    out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings;
    out.columns.reserve(agg_node.expressions.size());
    for (size_t i = 0u; i < agg_node.expressions.size(); ++i) {
        DeviceColumn c = MakeConstantColumnOnGpu(Value::BIGINT(count_val), LogicalType::BIGINT,
                                                 1ULL, state.device_id);
        if (i < agg_node.output_types.size() && c.logical_type != agg_node.output_types[i]) {
            c = CastColumnOnGpu(state, c, agg_node.output_types[i]);
        }
        out.columns.push_back(std::move(c));
    }
    return out;
}

TenzzaTableDesc BuildZeroMatCountTableDesc(const DeviceTable &tbl,
                                           std::vector<TenzzaColumnView> &views_out) {
    views_out.clear();
    views_out.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        views_out.push_back(tbl.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.num_cols = static_cast<uint32_t>(views_out.size());
    desc.row_count = tbl.row_count;
    desc.cols = views_out.empty() ? nullptr : &views_out[0];
    return desc;
}

bool TryEvalEquiJoinCountStarZeroMat(ExecRuntimeState &state, const DeviceTable &build_tbl,
                                     const DeviceTable &probe_tbl, bool build_is_left,
                                     const std::vector<const ExecJoinCondSpec *> &conds,
                                     int64_t &count_out) {
    count_out = 0LL;
    if (conds.empty() || conds.size() > TENZZA_JOIN_MAX_KEYS) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin()) {
        return false;
    }

    DeviceTable b_work;
    b_work.row_count = build_tbl.row_count;
    b_work.device_id = state.device_id;
    b_work.columns.reserve(conds.size());

    DeviceTable p_work;
    p_work.row_count = probe_tbl.row_count;
    p_work.device_id = state.device_id;
    p_work.columns.reserve(conds.size());
    ShareFilterBitmaskMeta(probe_tbl, p_work);

    std::vector<TenzzaJoinKeySpec> key_specs(conds.size());
    for (size_t k = 0u; k < conds.size(); ++k) {
        const ExecJoinCondSpec &jc = *conds[k];
        const Expression &b_expr = build_is_left ? *jc.left : *jc.right;
        const Expression &p_expr = build_is_left ? *jc.right : *jc.left;
        DeviceColumn b_col =
            EvaluateExprOnGpu(state, build_tbl, b_expr, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn p_col =
            EvaluateExprOnGpu(state, probe_tbl, p_expr, ExprLoweringSite::JOIN_RESIDUAL);
        if (b_col.logical_type != p_col.logical_type || b_col.dtype != p_col.dtype ||
            b_col.IsNativeNested() || p_col.IsNativeNested()) {
            return false;
        }
        auto prep_key = [&](DeviceColumn &col) {
            if (col.IsTransientDict()) {
                EnsureFlatOnGpu(col, state.device_id);
            } else if (state.device_id != 0 && col.IsGpuColumnStoreRef()) {
                EnsureFlatOnGpu(col, state.device_id);
            } else if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(col, state.device_id);
            }
        };
        prep_key(b_col);
        prep_key(p_col);

        std::memset(&key_specs[k], 0, sizeof(TenzzaJoinKeySpec));
        key_specs[k].build_col_idx = static_cast<uint32_t>(k);
        key_specs[k].probe_col_idx = static_cast<uint32_t>(k);
        key_specs[k].is_not_distinct_from =
            (jc.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        key_specs[k].collation_is_non_binary = 0u;
        key_specs[k].cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
        b_work.columns.push_back(std::move(b_col));
        p_work.columns.push_back(std::move(p_col));
    }

    std::vector<TenzzaColumnView> b_views;
    std::vector<TenzzaColumnView> p_views;
    const TenzzaTableDesc b_desc = BuildZeroMatCountTableDesc(b_work, b_views);
    const TenzzaTableDesc p_desc = BuildZeroMatCountTableDesc(p_work, p_views);

    TenzzaAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    agg_spec.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_COUNT_STAR);

    TenzzaAggPlanDesc agg_plan;
    std::memset(&agg_plan, 0, sizeof(agg_plan));
    agg_plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    agg_plan.num_keys = 0u;
    agg_plan.num_aggs = 1u;
    agg_plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    agg_plan.keys = nullptr;
    agg_plan.aggs = &agg_spec;
    agg_plan.d_global_filter_bitmask_or_null =
        p_work.has_filter_bitmask ? p_work.filter_bitmask.As<uint64_t>() : nullptr;

    DeviceColumn out_cnt_col = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                                    1ULL, 0ULL, true, state.device_id);
    TenzzaColumnView out_cnt_view = out_cnt_col.MakeMutableView();

    TenzzaAggResultDesc agg_res;
    std::memset(&agg_res, 0, sizeof(agg_res));
    agg_res.capacity_groups = 1ULL;
    agg_res.out_key_cols = nullptr;
    agg_res.out_agg_cols = &out_cnt_view;

    TenzzaJoinPlanDesc jplan;
    std::memset(&jplan, 0, sizeof(jplan));
    jplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
    jplan.variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    jplan.num_keys = static_cast<uint32_t>(key_specs.size());
    jplan.keys = &key_specs[0];
    jplan.enable_zero_mat_agg_sink = 1u;
    jplan.chained_agg_plan_or_null = &agg_plan;

    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.chained_agg_result_or_null = &agg_res;

    const int32_t rc = api.join_core_eval(&b_desc, &p_desc, &jplan, &jres, state.device_id);
    if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) {
        return false;
    }
    if (rc != TENZZA_JOIN_OK) {
        ThrowOnJoinStatus(rc);
    }
    state.RecordVariant("join.disjunctive_count_star_ie", "join_disjunctive_ie");
    state.RecordKernelLaunch(1ULL);

    if (agg_res.out_num_groups == 0ULL) {
        count_out = 0LL;
        return true;
    }
    int64_t h_cnt = 0LL;
    out_cnt_col.data.CopyToHost(&h_cnt, sizeof(int64_t));
    count_out = h_cnt;
    return true;
}

} // namespace

bool TryExecuteDisjunctiveInnerCountStarOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                              DeviceTable &out_table) {
    if (state.disable_specializations || !state.forced_variant.empty() ||
        g_join_algebraic_rewrite_depth > 0) {
        return false;
    }
    if (!IsCountStarOnlyUngroupedAgg(agg_node)) {
        return false;
    }
    if (!GetNativeAnalyticalApi().HasHashJoin()) {
        return false;
    }

    const ExecNode *cur = agg_node.children[0].get();
    size_t peeled = 0u;
    while (cur != nullptr && peeled < 8u && IsTrivialPassThroughProjForCountStar(*cur)) {
        cur = cur->children[0].get();
        ++peeled;
    }
    if (cur == nullptr ||
        (cur->kind != ExecNodeKind::ANY_JOIN && cur->kind != ExecNodeKind::COMPARISON_JOIN) ||
        cur->join_type != JoinType::INNER || !cur->join_conditions.empty() ||
        cur->join_predicate == nullptr || cur->children.size() != 2u ||
        !cur->children[0] || !cur->children[1]) {
        return false;
    }

    std::unordered_set<uint64_t> lhs_binds;
    lhs_binds.reserve(cur->children[0]->output_bindings.size());
    for (size_t i = 0u; i < cur->children[0]->output_bindings.size(); ++i) {
        lhs_binds.insert(PackBindingKey(cur->children[0]->output_bindings[i]));
    }
    std::unordered_set<uint64_t> rhs_binds;
    rhs_binds.reserve(cur->children[1]->output_bindings.size());
    for (size_t i = 0u; i < cur->children[1]->output_bindings.size(); ++i) {
        rhs_binds.insert(PackBindingKey(cur->children[1]->output_bindings[i]));
    }

    std::vector<DisjunctiveBranchPlan> branches;
    std::vector<const Expression *> shared_and;
    if (!ParseDisjunctiveEquiBranches(*cur->join_predicate, lhs_binds, rhs_binds,
                                      /*allow_shared_and=*/false, branches, shared_and)) {
        return false;
    }
    if (branches.size() < 2u || branches.size() > 4u || !shared_and.empty()) {
        return false;
    }

    size_t total_equi = 0u;
    for (size_t b = 0u; b < branches.size(); ++b) {
        if (!branches[b].pure_equi || branches[b].equi_conds.empty()) {
            return false;
        }
        total_equi += branches[b].equi_conds.size();
        for (size_t k = 0u; k < branches[b].equi_conds.size(); ++k) {
            const ExecJoinCondSpec &jc = branches[b].equi_conds[k];
            if (!jc.left || !jc.right || jc.left->return_type != jc.right->return_type) {
                return false;
            }
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(jc.left->return_type, dt) ||
                jc.left->return_type.IsNested()) {
                return false;
            }
        }
    }
    if (total_equi > TENZZA_JOIN_MAX_KEYS) {
        return false;
    }

    // Evaluate both join inputs ONCE (preserves determinism for LIMIT/etc. children).
    DeviceTable lhs_table = ExecuteExecNode(state, *cur->children[0]);
    DeviceTable rhs_table = ExecuteExecNode(state, *cur->children[1]);
    EnsureHostTableUploadedToGpu(state, lhs_table);
    EnsureHostTableUploadedToGpu(state, rhs_table);

    const uint64_t lhs_eff =
        (lhs_table.has_filter_bitmask && lhs_table.has_filter_surviving_count)
            ? lhs_table.filter_surviving_count
            : lhs_table.row_count;
    const uint64_t rhs_eff =
        (rhs_table.has_filter_bitmask && rhs_table.has_filter_surviving_count)
            ? rhs_table.filter_surviving_count
            : rhs_table.row_count;
    if (lhs_eff == 0ULL || rhs_eff == 0ULL) {
        out_table = BuildCountStarResultTable(state, agg_node, 0LL);
        return true;
    }

    const bool build_is_left = (lhs_eff <= rhs_eff);
    DeviceTable &build_tbl = build_is_left ? lhs_table : rhs_table;
    DeviceTable &probe_tbl = build_is_left ? rhs_table : lhs_table;
    if (build_tbl.has_filter_bitmask) {
        EnsureCompactedOnGpu(build_tbl, state.device_id);
        if (build_tbl.row_count == 0ULL) {
            out_table = BuildCountStarResultTable(state, agg_node, 0LL);
            return true;
        }
    }

    const uint32_t m = static_cast<uint32_t>(branches.size());
    const uint32_t total_masks = (1u << m);
    __int128 grand_total = 0;
    bool all_subsets_ok = true;

    for (uint32_t mask = 1u; mask < total_masks; ++mask) {
        uint32_t bits = 0u;
        std::vector<const ExecJoinCondSpec *> sub_conds;
        for (uint32_t b = 0u; b < m; ++b) {
            if ((mask & (1u << b)) == 0u) {
                continue;
            }
            ++bits;
            for (size_t k = 0u; k < branches[b].equi_conds.size(); ++k) {
                const ExecJoinCondSpec *cand = &branches[b].equi_conds[k];
                bool dup = false;
                for (size_t e = 0u; e < sub_conds.size(); ++e) {
                    if (sub_conds[e]->comparison == cand->comparison &&
                        sub_conds[e]->left->Equals(*cand->left) &&
                        sub_conds[e]->right->Equals(*cand->right)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    sub_conds.push_back(cand);
                }
            }
        }

        int64_t sub_cnt = 0LL;
        bool ok = false;
        for (int pass = 0; pass < 2; ++pass) {
            try {
                ok = TryEvalEquiJoinCountStarZeroMat(state, build_tbl, probe_tbl, build_is_left,
                                                     sub_conds, sub_cnt);
                break;
            } catch (const OutOfRangeException &) {
                if (pass == 0 && probe_tbl.has_filter_bitmask) {
                    EnsureCompactedOnGpu(probe_tbl, state.device_id);
                    if (probe_tbl.row_count == 0ULL) {
                        out_table = BuildCountStarResultTable(state, agg_node, 0LL);
                        return true;
                    }
                    continue;
                }
                throw;
            } catch (const ConversionException &) {
                if (pass == 0 && probe_tbl.has_filter_bitmask) {
                    EnsureCompactedOnGpu(probe_tbl, state.device_id);
                    if (probe_tbl.row_count == 0ULL) {
                        out_table = BuildCountStarResultTable(state, agg_node, 0LL);
                        return true;
                    }
                    continue;
                }
                throw;
            }
        }
        if (!ok) {
            all_subsets_ok = false;
            break;
        }
        if ((bits & 1u) != 0u) {
            grand_total += static_cast<__int128>(sub_cnt);
        } else {
            grand_total -= static_cast<__int128>(sub_cnt);
        }
    }

    if (all_subsets_ok) {
        if (grand_total < 0 ||
            grand_total > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
            throw OutOfRangeException("Disjunctive join COUNT(*) overflowed BIGINT range");
        }
        out_table = BuildCountStarResultTable(state, agg_node, static_cast<int64_t>(grand_total));
        return true;
    }

    if (probe_tbl.has_filter_bitmask) {
        EnsureCompactedOnGpu(probe_tbl, state.device_id);
    }
    DeviceTable joined = ExecuteJoinOnTables(state, *cur, lhs_table, rhs_table);
    EnsureCompactedOnGpu(joined, state.device_id);
    out_table = BuildCountStarResultTable(state, agg_node, static_cast<int64_t>(joined.row_count));
    return true;
}

} // namespace tenzza
} // namespace duckdb
