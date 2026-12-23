// SPDX-License-Identifier: Apache-2.0
// Native GPU Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` Zero-Mat Fusion (F6):
//   - Fuses 1..8-way INNER / SEMI / RIGHT_SEMI / ANTI / RIGHT_ANTI / LEFT / RIGHT equi-joins
//     directly into Zero-Mat Agg sink (`core_eval_v1` / `chained_probe_v1` with SMEM pre-agg)
//   - Applies L2-bounded SIP ZoneMap `.tzdb` RG pruning + L2-bounded Bloom pushdown
//   - Applies intra-query Scan/Filter CSE for 1-stage self-join -> Agg pipelines
// Strict -std=c++11.

#include "executor/ops_join_sip.hpp"
#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/ops_internal.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/join_runtime_aqe.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/gpu_cost_model.hpp"
#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/fragment_subtree_multi_agg_internal.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/duckdb_storage_stats.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace ops_detail {
uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows,
                                     uint64_t estimated_ndv, bool has_limit, uint32_t num_keys,
                                     uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap,
                                     uint64_t initial_floor);
} // namespace ops_detail

namespace {

bool TryUnwrapBijectiveCompressIntegral(const Expression &expr,
                                        const BoundColumnRefExpression *&inner_ref_out,
                                        uint64_t &domain_cap_out) {
    inner_ref_out = nullptr;
    domain_cap_out = 0ULL;
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const std::string lname = StringUtil::Lower(fn.function.name);
    uint64_t cap = 0ULL;
    if (lname == "__internal_compress_integral_utinyint" &&
        fn.return_type.id() == LogicalTypeId::UTINYINT) {
        cap = 257ULL;
    } else if (lname == "__internal_compress_integral_usmallint" &&
               fn.return_type.id() == LogicalTypeId::USMALLINT) {
        cap = 65537ULL;
    } else if (lname == "__internal_compress_integral_uinteger" &&
               fn.return_type.id() == LogicalTypeId::UINTEGER) {
        cap = 0ULL;
    } else if (lname == "__internal_compress_integral_ubigint" &&
               fn.return_type.id() == LogicalTypeId::UBIGINT) {
        cap = 0ULL;
    } else {
        return false;
    }
    const BoundColumnRefExpression &cr = fn.children[0]->Cast<BoundColumnRefExpression>();
    const Value &min_val = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (cr.depth != 0 || !cr.return_type.IsIntegral() || min_val.IsNull() ||
        min_val.type() != cr.return_type ||
        GetTypeIdSize(fn.return_type.InternalType()) >=
            GetTypeIdSize(cr.return_type.InternalType())) {
        return false;
    }
    inner_ref_out = &cr;
    domain_cap_out = cap;
    return true;
}

uint64_t IntegralTypeDomainCap(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
        return 3ULL;
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::UTINYINT:
        return 257ULL;
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::USMALLINT:
        return 65537ULL;
    default:
        return 0ULL;
    }
}

TenzzaTableDesc BuildTableDescAllowIndexedJoinAgg(const DeviceTable &tbl,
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

struct StarJoinStageInfo {
    const ExecNode *join_node;
    const ExecNode *build_node;
    bool build_is_left;
    TenzzaJoinKind join_kind;

    StarJoinStageInfo()
        : join_node(nullptr),
          build_node(nullptr),
          build_is_left(false),
          join_kind(TENZZA_JOIN_INNER) {}
};

struct StarAggItemInfo {
    TenzzaAggOpKind agg_op;
    LogicalType return_type;
    TenzzaDType kernel_out_dtype;
    uint8_t decimal_post_scale;
    bool has_value_expr;
    unique_ptr<Expression> value_expr;

    StarAggItemInfo()
        : agg_op(TENZZA_AGG_OP_COUNT_STAR),
          return_type(LogicalType::BIGINT),
          kernel_out_dtype(TENZZA_DTYPE_I64),
          decimal_post_scale(0u),
          has_value_expr(false) {}
};

bool InlineProjIntoExprAgg(unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < proj_node.output_bindings.size() && i < proj_node.expressions.size();
             ++i) {
            if (proj_node.output_bindings[i] == cr.binding) {
                if (!proj_node.expressions[i]) {
                    return false;
                }
                expr_ptr = proj_node.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index < proj_node.expressions.size() && proj_node.expressions[br.index]) {
            expr_ptr = proj_node.expressions[br.index]->Copy();
            return true;
        }
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineProjIntoExprAgg(child, proj_node)) {
            ok = false;
        }
    });
    return ok;
}

bool TryMapStarJoinStage(const ExecNode &node, TenzzaJoinKind &out_kind, bool &out_fixed_dir,
                         bool &out_build_is_left) {
    out_kind = TENZZA_JOIN_INNER;
    out_fixed_dir = false;
    out_build_is_left = false;
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_conditions.size() > UINT32_MAX || node.join_predicate != nullptr) {
        return false;
    }
    switch (node.join_type) {
    case JoinType::INNER:
        out_kind = TENZZA_JOIN_INNER;
        out_fixed_dir = false;
        out_build_is_left = false;
        break;
    case JoinType::SEMI:
        out_kind = TENZZA_JOIN_SEMI;
        out_fixed_dir = true;
        out_build_is_left = false;
        break;
    case JoinType::RIGHT_SEMI:
        out_kind = TENZZA_JOIN_SEMI;
        out_fixed_dir = true;
        out_build_is_left = true;
        break;
    case JoinType::ANTI:
        out_kind = TENZZA_JOIN_ANTI;
        out_fixed_dir = true;
        out_build_is_left = false;
        break;
    case JoinType::RIGHT_ANTI:
        out_kind = TENZZA_JOIN_ANTI;
        out_fixed_dir = true;
        out_build_is_left = true;
        break;
    case JoinType::LEFT:
        out_kind = TENZZA_JOIN_LEFT;
        out_fixed_dir = true;
        out_build_is_left = false;
        break;
    case JoinType::RIGHT:
        out_kind = TENZZA_JOIN_LEFT;
        out_fixed_dir = true;
        out_build_is_left = true;
        break;
    case JoinType::MARK:
        out_kind = TENZZA_JOIN_MARK;
        out_fixed_dir = true;
        out_build_is_left = false;
        break;
    default:
        return false;
    }

    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) {
            return false;
        }
        if (cond.comparison != ExpressionType::COMPARE_EQUAL &&
            cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
        if (cond.left->return_type != cond.right->return_type) {
            return false;
        }
        if (ExprContainsErrorFunction(*cond.left) || ExprContainsErrorFunction(*cond.right)) {
            return false;
        }
    }
    return true;
}

bool IsEligibleStarEquiJoin(const ExecNode &node) {
    TenzzaJoinKind jk = TENZZA_JOIN_INNER;
    bool fixed = false, bil = false;
    return TryMapStarJoinStage(node, jk, fixed, bil);
}

bool IsTrivialStarProj(const ExecNode &pn) {
    if (pn.kind != ExecNodeKind::PROJECTION) {
        return false;
    }
    for (size_t i = 0u; i < pn.expressions.size(); ++i) {
        if (!pn.expressions[i]) {
            return false;
        }
        const ExpressionClass cls = pn.expressions[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) {
            return false;
        }
    }
    return true;
}

bool IsScalarSipKeyDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_F32 ||
           dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL;
}

struct ScopedActiveSipBloomPush {
    std::vector<ActiveSipBloomBinding> *vec;
    size_t base_size;
    explicit ScopedActiveSipBloomPush(std::vector<ActiveSipBloomBinding> &v)
        : vec(&v), base_size(v.size()) {}
    ~ScopedActiveSipBloomPush() {
        if (vec != nullptr && vec->size() > base_size) {
            vec->resize(base_size);
        }
    }
    void Push(const ActiveSipBloomBinding &b) {
        if (vec != nullptr) {
            vec->push_back(b);
        }
    }
private:
    ScopedActiveSipBloomPush(const ScopedActiveSipBloomPush &);
    ScopedActiveSipBloomPush &operator=(const ScopedActiveSipBloomPush &);
};

// Widening integer keys preserve equality, NULLs and error behavior, including
// when a lazy mask skips part of the input. Keep the original payload binding.
const BoundColumnRefExpression *StarKeyInput(const Expression &key, bool allow_widening) {
    const Expression *src = &key;
    if (allow_widening && key.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = key.Cast<BoundCastExpression>();
        const LogicalTypeId dst = key.return_type.id();
        if (cast.try_cast || !cast.child || dst == LogicalTypeId::HUGEINT ||
            dst == LogicalTypeId::UHUGEINT ||
            !subtree_multi_agg_detail::IsLosslessWideningIntCast(cast.child->return_type.id(), dst)) {
            return nullptr;
        }
        src = cast.child.get();
    }
    if (src->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return nullptr;
    const BoundColumnRefExpression &ref = src->Cast<BoundColumnRefExpression>();
    return ref.depth == 0 ? &ref : nullptr;
}

bool CanLowerStarAggExpr(const Expression &expr, ExprLoweringSite site) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) return true;
    ExprLoweringOptions opts;
    opts.site = site;
    const LoweredExprProgram chk = ExprProgramLowerer::LowerExpression(expr, opts);
    return chk.ok && !chk.uses_int128 && chk.string_ops.empty() &&
           chk.program.output_dtype != TENZZA_DTYPE_I128 && chk.program.max_live_regs <= 16u;
}

bool LowerExprToCombinedMultiTableProg(
    const Expression &expr, const std::unordered_map<uint64_t, uint32_t> &combined_bind_map,
    uint32_t total_combined_cols, ExprLoweringSite site, LoweredExprProgram &out_prog) {
    if (total_combined_cols > 255u) {
        return false;
    }
    ExprLoweringOptions opts;
    opts.site = site;
    out_prog = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!out_prog.ok || out_prog.uses_int128 || !out_prog.string_ops.empty() ||
        out_prog.program.collation_is_non_binary != 0u ||
        out_prog.program.output_dtype == TENZZA_DTYPE_I128 ||
        out_prog.program.max_live_regs > 16u || out_prog.program.num_instructions == 0u ||
        out_prog.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return false;
    }
    std::vector<uint8_t> remap(out_prog.inputs.size(), 0u);
    for (size_t i = 0u; i < out_prog.inputs.size(); ++i) {
        if (out_prog.inputs[i].is_bound_ref) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            combined_bind_map.find(PackSipBindingKey(out_prog.inputs[i].binding));
        if (it == combined_bind_map.end() || it->second > 255u) {
            return false;
        }
        remap[i] = static_cast<uint8_t>(it->second);
    }
    for (uint16_t pc = 0u; pc < out_prog.program.num_instructions; ++pc) {
        TenzzaExprInstr &ins = out_prog.program.instructions[pc];
        if (ins.result_type == TENZZA_DTYPE_I128) {
            return false;
        }
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= remap.size()) {
                return false;
            }
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    out_prog.program.num_inputs = static_cast<uint8_t>(total_combined_cols);
    return true;
}

DeviceTable MakeEmptyStarUngroupedRow(ExecRuntimeState &state, const ExecNode &agg_node,
                                         const std::vector<StarAggItemInfo> &items) {
    DeviceTable out;
    out.row_count = 1ULL;
    out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings;
    out.columns.reserve(items.size());
    for (size_t a = 0u; a < items.size(); ++a) {
        if (items[a].agg_op == TENZZA_AGG_OP_COUNT_STAR || items[a].agg_op == TENZZA_AGG_OP_COUNT) {
            out.columns.push_back(MakeConstantColumnOnGpu(
                Value::BIGINT(0LL), items[a].return_type, 1ULL, state.device_id));
        } else {
            out.columns.push_back(
                MakeAllNullColumnOnGpu(items[a].return_type, 1ULL, state.device_id));
        }
    }
    return out;
}

// Compacts only key columns when a SEMI/ANTI build table carries a lazy filter_bitmask
// and has wide unreferenced payload columns (avoiding 32-bit VARCHAR overflow).
void CompactStarBuildTable(ExecRuntimeState &state, DeviceTable &btbl,
                           const StarJoinStageInfo &st, bool allow_widening) {
    if (!btbl.has_filter_bitmask) {
        return;
    }
    if ((st.join_kind == TENZZA_JOIN_SEMI || st.join_kind == TENZZA_JOIN_ANTI) &&
        btbl.columns.size() >= 2u) {
        std::unordered_set<uint64_t> key_binds;
        for (size_t k = 0u; k < st.join_node->join_conditions.size(); ++k) {
            const ExecJoinCondSpec &cond = st.join_node->join_conditions[k];
            const Expression &bexpr = st.build_is_left ? *cond.left : *cond.right;
            const BoundColumnRefExpression *bref = StarKeyInput(bexpr, allow_widening);
            if (bref != nullptr) {
                key_binds.insert(PackSipBindingKey(bref->binding));
            }
        }
        std::vector<size_t> keep_cols;
        for (size_t c = 0u; c < btbl.bindings.size() && c < btbl.columns.size(); ++c) {
            if (key_binds.find(PackSipBindingKey(btbl.bindings[c])) != key_binds.end()) {
                keep_cols.push_back(c);
            }
        }
        if (!keep_cols.empty() && keep_cols.size() < btbl.columns.size()) {
            DeviceTable slim;
            slim.row_count = btbl.row_count;
            slim.device_id = btbl.device_id;
            slim.has_filter_bitmask = true;
            slim.filter_bitmask = btbl.filter_bitmask.Share();
            slim.has_filter_surviving_count = btbl.has_filter_surviving_count;
            slim.filter_surviving_count = btbl.filter_surviving_count;
            slim.bindings.reserve(keep_cols.size());
            slim.columns.reserve(keep_cols.size());
            for (size_t i = 0u; i < keep_cols.size(); ++i) {
                slim.bindings.push_back(btbl.bindings[keep_cols[i]]);
                slim.columns.push_back(ShareColumn(btbl.columns[keep_cols[i]]));
            }
            EnsureCompactedOnGpu(slim, state.device_id);
            btbl = std::move(slim);
            return;
        }
    }
    EnsureCompactedOnGpu(btbl, state.device_id);
}

} // namespace

// ============================================================================
// F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` Zero-Mat Fusion
// ============================================================================

bool TryExecuteStarJoinAggFusion(ExecRuntimeState &state, const ExecNode &agg_node,
                                 DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || agg_node.has_extended_aggs || agg_node.has_grouping_sets ||
        agg_node.has_agg_filters || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS ||
        agg_node.expressions.empty() || agg_node.expressions.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin()) {
        return false;
    }

    if (TryExecuteDisjunctiveInnerCountStarOnGpu(state, agg_node, out_table)) {
        return true;
    }

    const bool planner_selected_star =
        (agg_node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG) ||
        agg_node.opt_prefer_zeromat_star;
    if (!planner_selected_star && state.forced_variant.empty()) {
        return false;
    }

    int32_t join_variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    const bool forced_part_zeromat = (state.forced_variant == "join.partitioned_zeromat");
    if (!state.forced_variant.empty() && !forced_part_zeromat) {
        if (TryParseForcedJoinVariant(state.forced_variant, join_variant_hint)) {
            if (!IsCoreJoinVariant(join_variant_hint)) return false;
        } else if (!(state.forced_variant == "agg.a0_tree_rle" && agg_node.groups.empty()) &&
                   !(state.forced_variant == "agg.a4_global_hash" && !agg_node.groups.empty()) &&
                   !(state.forced_variant == "agg.l2_radix" && !agg_node.groups.empty())) {
            return false;
        }
    }

    // Peel intermediate PROJECTIONs (arbitrary trivial + up to 2 non-trivial) and at most
    // 1 post-join INNER FILTER between AGGREGATE and the top star join (A2.5).
    std::vector<const ExecNode *> peeled_projs;
    std::vector<const ExecNode *> peeled_projs_below_filter;
    const ExecNode *post_join_filter = nullptr;
    size_t non_trivial_projs = 0u;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
           peeled_projs.size() < 16u && cur->children.size() == 1u && cur->children[0]) {
        const bool trivial = IsTrivialStarProj(*cur);
        if (!trivial && non_trivial_projs >= 2u) {
            break;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i] || ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
        }
        if (!trivial) {
            ++non_trivial_projs;
        }
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur != nullptr && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0] && !cur->has_qualify_topk && !cur->expressions.empty()) {
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() ||
                cur->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
        }
        post_join_filter = cur;
        cur = cur->children[0].get();
        while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
               peeled_projs_below_filter.size() < 16u && cur->children.size() == 1u &&
               cur->children[0] && IsTrivialStarProj(*cur)) {
            peeled_projs_below_filter.push_back(cur);
            peeled_projs.push_back(cur);
            cur = cur->children[0].get();
        }
    }
    if (cur == nullptr || !IsEligibleStarEquiJoin(*cur)) {
        return false;
    }
    // Post-join WHERE filters may ONLY fuse into stage_plans[S-1].residual_expr_or_null
    // when the top join is strictly INNER (NEVER LEFT/RIGHT/FULL/SEMI/ANTI/MARK).
    if (post_join_filter != nullptr && cur->join_type != JoinType::INNER) {
        return false;
    }

    // Walk down 1..8 linear INNER/SEMI/ANTI/LEFT equi-join stages.
    std::vector<StarJoinStageInfo> top_down_stages;
    const ExecNode *probe_node = nullptr;
    const ExecNode *jcur = cur;
    while (jcur != nullptr && top_down_stages.size() < TENZZA_JOIN_MAX_CHAIN_DEPTH) {
        TenzzaJoinKind jk = TENZZA_JOIN_INNER;
        bool fixed_dir = false, fixed_bil = false;
        if (!TryMapStarJoinStage(*jcur, jk, fixed_dir, fixed_bil)) {
            break;
        }
        const ExecNode *c0 = jcur->children[0].get();
        const ExecNode *c1 = jcur->children[1].get();
        if (fixed_dir) {
            StarJoinStageInfo st;
            st.join_node = jcur;
            st.join_kind = jk;
            st.build_is_left = fixed_bil;
            st.build_node = fixed_bil ? c0 : c1;
            const ExecNode *next_p = fixed_bil ? c1 : c0;
            top_down_stages.push_back(st);
            if (top_down_stages.size() < TENZZA_JOIN_MAX_CHAIN_DEPTH &&
                IsEligibleStarEquiJoin(*next_p)) {
                jcur = next_p;
            } else {
                probe_node = next_p;
                break;
            }
        } else {
            const bool j0 = IsEligibleStarEquiJoin(*c0);
            const bool j1 = IsEligibleStarEquiJoin(*c1);
            if (j0 != j1 && top_down_stages.size() + 1u <= TENZZA_JOIN_MAX_CHAIN_DEPTH) {
                StarJoinStageInfo st;
                st.join_node = jcur;
                st.join_kind = TENZZA_JOIN_INNER;
                st.build_is_left = j1;
                st.build_node = j1 ? c0 : c1;
                top_down_stages.push_back(st);
                jcur = j1 ? c1 : c0;
            } else {
                SipProbeTzdbPlan tp0, tp1;
                const bool tz0 = TryAnalyzeSipProbeTzdbPlan(state, *c0, tp0);
                const bool tz1 = TryAnalyzeSipProbeTzdbPlan(state, *c1, tp1);
                bool build_is_left = (tz1 && !tz0) ||
                                     (tz0 && tz1 && tp1.tz->total_rows() > tp0.tz->total_rows());
                if (!tz0 && !tz1) {
                    const uint64_t e0 = c0->has_estimated_cardinality ? c0->estimated_cardinality : 0ULL;
                    const uint64_t e1 = c1->has_estimated_cardinality ? c1->estimated_cardinality : 0ULL;
                    if (e1 > e0 && e1 > 0ULL) build_is_left = true;
                }
                StarJoinStageInfo st;
                st.join_node = jcur;
                st.join_kind = TENZZA_JOIN_INNER;
                st.build_is_left = build_is_left;
                st.build_node = build_is_left ? c0 : c1;
                top_down_stages.push_back(st);
                probe_node = build_is_left ? c1 : c0;
                break;
            }
        }
    }
    if (probe_node == nullptr || top_down_stages.empty()) {
        return false;
    }
    if (top_down_stages.size() > 1u &&
        (join_variant_hint == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST ||
         join_variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED)) {
        return false;
    }

    // Reverse stages so stage[0] is bottom-most and stage[S-1] is top-most.
    std::vector<StarJoinStageInfo> stages(top_down_stages.rbegin(), top_down_stages.rend());
    const uint32_t S = static_cast<uint32_t>(stages.size());

    unique_ptr<Expression> post_filter_expr;
    if (post_join_filter != nullptr) {
        if (post_join_filter->expressions.size() == 1u) {
            post_filter_expr = post_join_filter->expressions[0]->Copy();
        } else {
            unique_ptr<BoundConjunctionExpression> conj =
                make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
            for (size_t fi = 0u; fi < post_join_filter->expressions.size(); ++fi) {
                conj->children.push_back(post_join_filter->expressions[fi]->Copy());
            }
            post_filter_expr = std::move(conj);
        }
        for (size_t p = 0u; p < peeled_projs_below_filter.size(); ++p) {
            if (!InlineProjIntoExprAgg(post_filter_expr, *peeled_projs_below_filter[p])) {
                return false;
            }
        }
        CheckNonBinaryCollationOrThrow(*post_filter_expr);
        if (!CanLowerStarAggExpr(*post_filter_expr, ExprLoweringSite::WHERE_FILTER)) {
            return false;
        }
    }

    // Inline peeled PROJECTION layers into copies of group keys and aggregate value expressions.
    std::vector<unique_ptr<Expression> > inlined_groups;
    std::vector<CaseEnumKeyDict> case_enum_dicts(agg_node.groups.size());
    inlined_groups.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || ExprContainsErrorFunction(*agg_node.groups[k])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
        unique_ptr<Expression> cp = agg_node.groups[k]->Copy();
        for (size_t p = 0u; p < peeled_projs.size(); ++p) {
            if (!InlineProjIntoExprAgg(cp, *peeled_projs[p])) {
                return false;
            }
        }
        if (state.forced_variant.empty() && k < agg_node.output_types.size() &&
            agg_node.output_types[k].id() == LogicalTypeId::VARCHAR) {
            unique_ptr<Expression> enum_cp;
            std::vector<std::string> enum_dict;
            if (TryRewriteVarcharCaseToInt32Enum(*cp, enum_cp, enum_dict)) {
                cp = std::move(enum_cp);
                case_enum_dicts[k].active = true;
                case_enum_dicts[k].orig_type = agg_node.output_types[k];
                case_enum_dicts[k].dict_vals = std::move(enum_dict);
            }
        }
        if (!CanLowerStarAggExpr(*cp, ExprLoweringSite::GROUP_BY_KEY)) {
            return false;
        }
        inlined_groups.push_back(std::move(cp));
    }

    std::vector<StarAggItemInfo> agg_items;
    agg_items.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        CheckNonBinaryCollationOrThrow(ba);
        if (ba.IsDistinct() || ba.filter != nullptr ||
            (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(ba.function.name);
        StarAggItemInfo item;
        item.return_type = ba.return_type;
        if (lname == "count_star" || (lname == "count" && ba.children.empty())) {
            item.agg_op = TENZZA_AGG_OP_COUNT_STAR;
            item.kernel_out_dtype = TENZZA_DTYPE_I64;
        } else if (lname == "count" && ba.children.size() == 1u) {
            item.agg_op = TENZZA_AGG_OP_COUNT;
            item.kernel_out_dtype = TENZZA_DTYPE_I64;
            item.has_value_expr = true;
        } else if ((lname == "sum" || lname == "sum_no_overflow") && ba.children.size() == 1u) {
            item.has_value_expr = true;
            if (ba.return_type.id() == LogicalTypeId::DOUBLE ||
                ba.return_type.id() == LogicalTypeId::FLOAT) {
                item.agg_op = TENZZA_AGG_OP_SUM_F64;
                item.kernel_out_dtype = TENZZA_DTYPE_F64;
            } else {
                item.agg_op = TENZZA_AGG_OP_SUM_I128;
                item.kernel_out_dtype = TENZZA_DTYPE_I128;
            }
        } else if (lname == "avg" && ba.children.size() == 1u) {
            item.agg_op = TENZZA_AGG_OP_AVG;
            item.kernel_out_dtype = TENZZA_DTYPE_F64;
            item.has_value_expr = true;
        } else if ((lname == "min" || lname == "max") && ba.children.size() == 1u) {
            item.agg_op = (lname == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
            item.has_value_expr = true;
            if (!TryMapLogicalTypeToBridgeDType(ba.return_type, item.kernel_out_dtype)) {
                return false;
            }
        } else {
            return false;
        }

        if (item.has_value_expr) {
            if (!ba.children[0] || ExprContainsErrorFunction(*ba.children[0])) {
                return false;
            }
            unique_ptr<Expression> vcp = ba.children[0]->Copy();
            for (size_t p = 0u; p < peeled_projs.size(); ++p) {
                if (!InlineProjIntoExprAgg(vcp, *peeled_projs[p])) {
                    return false;
                }
            }
            TenzzaDType in_dt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(vcp->return_type, in_dt)) {
                return false;
            }
            if (item.agg_op == TENZZA_AGG_OP_SUM_I128 &&
                (in_dt == TENZZA_DTYPE_I128 || in_dt == TENZZA_DTYPE_VARCHAR ||
                 in_dt == TENZZA_DTYPE_F32 || in_dt == TENZZA_DTYPE_F64)) {
                return false;
            }
            if (item.agg_op >= TENZZA_AGG_OP_SUM_F64 &&
                (in_dt == TENZZA_DTYPE_VARCHAR || in_dt == TENZZA_DTYPE_I128)) {
                return false;
            }
            if (vcp->return_type.id() == LogicalTypeId::DECIMAL) {
                const uint8_t dec_s = DecimalType::GetScale(vcp->return_type);
                if (item.agg_op == TENZZA_AGG_OP_AVG && dec_s > 0u) {
                    item.decimal_post_scale = dec_s;
                } else if (item.agg_op == TENZZA_AGG_OP_SUM_F64 && dec_s > 0u) {
                    return false;
                }
            }
            if ((item.agg_op == TENZZA_AGG_OP_MIN || item.agg_op == TENZZA_AGG_OP_MAX) &&
                item.kernel_out_dtype != in_dt) {
                return false;
            }
            if (!CanLowerStarAggExpr(*vcp, ExprLoweringSite::AGG_INPUT)) {
                return false;
            }
            item.value_expr = std::move(vcp);
        }
        agg_items.push_back(std::move(item));
    }

    // Validate all stage key inputs before executing any child.
    for (uint32_t s = 0u; s < S; ++s) {
        const ExecNode &jn = *stages[s].join_node;
        for (size_t k = 0u; k < jn.join_conditions.size(); ++k) {
            const ExecJoinCondSpec &cond = jn.join_conditions[k];
            if (!StarKeyInput(*cond.left, S == 1u) || !StarKeyInput(*cond.right, S == 1u)) {
                return false;
            }
        }
    }

    auto finish_empty_star_agg = [&]() -> bool {
        if (inlined_groups.empty()) {
            state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
            out_table = MakeEmptyStarUngroupedRow(state, agg_node, agg_items);
        } else {
            state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
            out_table =
                MakeEmptySipTable(agg_node.output_types, agg_node.output_bindings, state.device_id);
        }
        return true;
    };

    // Execute build tables[0..S-1] (or CSE pair for 1-stage self-join->agg).
    std::vector<DeviceTable> build_tables(S);
    DeviceTable probe_table;
    bool probe_evaluated = false;
    bool used_self_cse = false;
    bool any_empty_blocking_build = false;

    if (S == 1u &&
        TryExecuteIdenticalScanFilterPair(state, *stages[0].build_node, *probe_node,
                                          build_tables[0], probe_table)) {
        used_self_cse = true;
        probe_evaluated = true;
        CompactStarBuildTable(state, build_tables[0], stages[0], true);
        if (build_tables[0].row_count == 0ULL &&
            (stages[0].join_kind == TENZZA_JOIN_INNER || stages[0].join_kind == TENZZA_JOIN_SEMI)) {
            any_empty_blocking_build = true;
        }
    } else {
        for (uint32_t s = 0u; s < S; ++s) {
            build_tables[s] = ExecuteExecNode(state, *stages[s].build_node);
            EnsureHostTableUploadedToGpu(state, build_tables[s]);
            CompactStarBuildTable(state, build_tables[s], stages[s], S == 1u);
            if (build_tables[s].row_count == 0ULL &&
                (stages[s].join_kind == TENZZA_JOIN_INNER ||
                 stages[s].join_kind == TENZZA_JOIN_SEMI)) {
                any_empty_blocking_build = true;
                if (state.forced_variant.empty() && !NodeSubtreeContainsErrorFunc(*probe_node)) {
                    break;
                }
            }
        }
    }

    if (any_empty_blocking_build && state.forced_variant.empty() &&
        !NodeSubtreeContainsErrorFunc(*probe_node)) {
        return finish_empty_star_agg();
    }

    const GpuHardwareCostProfile hw_prof = QueryGpuHardwareCostProfile(state.device_id);

    // Pre-probe SIP Bloom construction & RAII pushdown onto `state.active_sip_blooms` (A2.4)
    // so probe scans (Mode F0) and probe pre-aggs (E5) prune non-matching rows in-flight.
    std::vector<std::unique_ptr<ScopedSipBloomFilter> > pre_probe_blooms(S);
    std::vector<uint32_t> pre_probe_bloom_bcol(S, std::numeric_limits<uint32_t>::max());
    std::vector<uint8_t> pre_probe_bloom_applied(S, 0u);
    {
        ScopedActiveSipBloomPush sip_push_guard(state.active_sip_blooms);
        std::vector<std::pair<uint32_t, size_t> > pushed_sip_slots;
        if (!probe_evaluated && !state.disable_specializations && state.forced_variant.empty() &&
            !used_self_cse && !NodeSubtreeContainsErrorFunc(*probe_node) &&
            api.join_bloom_build != nullptr) {
            std::unordered_set<uint64_t> probe_out_binds;
            probe_out_binds.reserve(probe_node->output_bindings.size());
            for (size_t i = 0u; i < probe_node->output_bindings.size(); ++i) {
                probe_out_binds.insert(PackSipBindingKey(probe_node->output_bindings[i]));
            }
            const uint64_t est_probe_rows =
                (probe_node->has_estimated_cardinality && probe_node->estimated_cardinality > 0ULL)
                    ? probe_node->estimated_cardinality
                    : 0ULL;
            for (uint32_t s = 0u; s < S; ++s) {
                if (stages[s].join_kind != TENZZA_JOIN_INNER &&
                    stages[s].join_kind != TENZZA_JOIN_SEMI) {
                    continue;
                }
                const uint64_t brows = build_tables[s].row_count;
                if (brows == 0ULL || brows > 2000000ULL) {
                    continue;
                }
                if (est_probe_rows > 0ULL &&
                    !EvaluateSipPushdownBenefit(hw_prof, brows, est_probe_rows)) {
                    continue;
                }
                const ExecNode &jn = *stages[s].join_node;
                if (jn.join_conditions.size() != 1u) {
                    continue;
                }
                const ExecJoinCondSpec &cond = jn.join_conditions[0];
                if (cond.comparison != ExpressionType::COMPARE_EQUAL) {
                    continue;
                }
                const Expression &bexpr = stages[s].build_is_left ? *cond.left : *cond.right;
                const Expression &pexpr = stages[s].build_is_left ? *cond.right : *cond.left;
                if (bexpr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
                    pexpr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                    continue;
                }
                const BoundColumnRefExpression &bcr = bexpr.Cast<BoundColumnRefExpression>();
                const BoundColumnRefExpression &pcr = pexpr.Cast<BoundColumnRefExpression>();
                if (bcr.depth != 0 || pcr.depth != 0 ||
                    probe_out_binds.find(PackSipBindingKey(pcr.binding)) ==
                        probe_out_binds.end()) {
                    continue;
                }
                ColumnBinding scan_bind;
                if (!TraceScalarProbeKeyToScanBinding(probe_node, pexpr, scan_bind, true,
                                                      state.dag_cte_cache)) {
                    continue;
                }
                idx_t bslot = 0;
                if (!build_tables[s].FindColumnByBinding(bcr.binding, bslot)) {
                    continue;
                }
                DeviceColumn &bcol = build_tables[s].columns[bslot];
                if (!IsScalarSipKeyDType(bcol.dtype) || bcol.logical_type != pcr.return_type) {
                    continue;
                }
                if ((state.device_id != 0 && bcol.IsGpuColumnStoreRef()) ||
                    JoinNeedsFlatKey(bcol, state.device_id, false)) {
                    EnsureFlatOnGpu(bcol, state.device_id);
                }
                std::vector<TenzzaColumnView> bviews;
                const TenzzaTableDesc bdesc =
                    BuildTableDescAllowIndexedJoinAgg(build_tables[s], bviews);
                TenzzaJoinKeySpec bks;
                std::memset(&bks, 0, sizeof(bks));
                bks.build_col_idx = static_cast<uint32_t>(bslot);
                bks.probe_col_idx = 0u;
                bks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
                std::unique_ptr<ScopedSipBloomFilter> bf(new ScopedSipBloomFilter());
                const int32_t brc =
                    api.join_bloom_build(&bdesc, &bks, 1u, &bf->handle, state.device_id);
                if (brc == TENZZA_JOIN_OK) {
                    bf->active = true;
                    state.RecordKernelLaunch(1ULL);
                    if (bf->handle.bloom_fp_pct <= 50u) {
                        ActiveSipBloomBinding binding;
                        binding.probe_binding_key = PackSipBindingKey(scan_bind);
                        binding.bloom = &bf->handle;
                        binding.key_dtype = bcol.dtype;
                        binding.applied = false;
                        pre_probe_blooms[s] = std::move(bf);
                        pre_probe_bloom_bcol[s] = static_cast<uint32_t>(bslot);
                        const size_t push_idx = state.active_sip_blooms.size();
                        sip_push_guard.Push(binding);
                        pushed_sip_slots.push_back(std::make_pair(s, push_idx));
                    }
                }
            }
        }

        // Optional L2-bounded SIP ZoneMap `.tzdb` RG pruning on probe_node from INNER/SEMI builds.
        if (!probe_evaluated && state.forced_variant.empty() &&
            !NodeSubtreeContainsErrorFunc(*probe_node)) {
            SipProbeTzdbPlan probe_tz;
            if (TryAnalyzeSipProbeTzdbPlan(state, *probe_node, probe_tz) &&
                probe_tz.tz->rg_count() >= 1u) {
                std::vector<const Expression *> rg_pexprs;
                std::vector<uint8_t> rg_ndf;
                std::vector<SipBuildKeyBounds> rg_bounds;
                for (uint32_t s = 0u; s < S; ++s) {
                    if (stages[s].join_kind != TENZZA_JOIN_INNER &&
                        stages[s].join_kind != TENZZA_JOIN_SEMI) {
                        continue;
                    }
                    const ExecNode &jn = *stages[s].join_node;
                    for (size_t k = 0u; k < jn.join_conditions.size(); ++k) {
                        const ExecJoinCondSpec &cond = jn.join_conditions[k];
                        const Expression &bexpr = stages[s].build_is_left ? *cond.left : *cond.right;
                        const Expression &pexpr = stages[s].build_is_left ? *cond.right : *cond.left;
                        if (pexpr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) continue;
                        const BoundColumnRefExpression &pcr = pexpr.Cast<BoundColumnRefExpression>();
                        if (pcr.depth != 0 ||
                            probe_tz.root_bind_to_tzdb_col.find(PackSipBindingKey(pcr.binding)) ==
                                probe_tz.root_bind_to_tzdb_col.end()) {
                            continue;
                        }
                        const BoundColumnRefExpression *bcr = StarKeyInput(bexpr, false);
                        if (!bcr) continue;
                        idx_t bslot = 0;
                        if (!build_tables[s].FindColumnByBinding(bcr->binding, bslot)) continue;
                        SipBuildKeyBounds kb;
                        if (ExtractBuildKeyMinMaxOnGpu(state, build_tables[s].columns[bslot], true, kb)) {
                            const bool is_ndf =
                                (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM);
                            if (!is_ndf && !kb.has_non_null) {
                                SetStorageBackend("tzdb");
                                SetStorageIoTransport(IoTransportKindToName(probe_tz.tz->transport_kind()));
                                if (probe_tz.tz->rg_count() > 0u) {
                                    AddStorageRgPruned(static_cast<int64_t>(probe_tz.tz->rg_count()));
                                }
                                return finish_empty_star_agg();
                            }
                            if (kb.has_bounds || kb.has_null) {
                                rg_pexprs.push_back(&pexpr);
                                rg_ndf.push_back(is_ndf ? 1u : 0u);
                                rg_bounds.push_back(kb);
                            }
                        }
                    }
                }
                if (!rg_pexprs.empty()) {
                    bool all_pruned = false;
                    if (TryPruneTzdbProbeWithBuildBounds(state, probe_tz, rg_pexprs, rg_ndf,
                                                         rg_bounds, probe_table, all_pruned)) {
                        if (all_pruned) {
                            return finish_empty_star_agg();
                        }
                        probe_evaluated = true;
                    }
                }
            }
        }

        if (!probe_evaluated) {
            probe_table = ExecuteExecNode(state, *probe_node);
            EnsureHostTableUploadedToGpu(state, probe_table);
        }

        for (size_t i = 0u; i < pushed_sip_slots.size(); ++i) {
            const uint32_t stage_s = pushed_sip_slots[i].first;
            const size_t slot_idx = pushed_sip_slots[i].second;
            if (slot_idx < state.active_sip_blooms.size() &&
                state.active_sip_blooms[slot_idx].applied) {
                pre_probe_bloom_applied[stage_s] = 1u;
            }
        }
    }

    // For S == 1 INNER join->agg, put the smaller unmasked side on the build side!
    if (S == 1u && stages[0].join_kind == TENZZA_JOIN_INNER && !probe_table.has_filter_bitmask &&
        probe_table.row_count < build_tables[0].row_count) {
        std::swap(build_tables[0], probe_table);
        stages[0].build_is_left = !stages[0].build_is_left;
        pre_probe_blooms[0].reset();
        pre_probe_bloom_applied[0] = 0u;
        pre_probe_bloom_bcol[0] = std::numeric_limits<uint32_t>::max();
    }

    // ZeroMat Runtime Breaker AQE (B2.2): check observed post-breaker probe/build row counts
    // against EvaluateStarZeroMatBenefit and the device VRAM budget (`total_vram_bytes / 3`).
    const uint64_t eff_probe_rows =
        (probe_table.has_filter_bitmask && probe_table.has_filter_surviving_count &&
         probe_table.filter_surviving_count <= probe_table.row_count)
            ? probe_table.filter_surviving_count
            : probe_table.row_count;
    uint64_t total_build_rows = 0ULL;
    for (uint32_t s = 0u; s < S; ++s) {
        total_build_rows += build_tables[s].row_count;
    }
    if (state.forced_variant.empty() && eff_probe_rows > 0ULL && total_build_rows > 0ULL) {
        const uint64_t vram_budget =
            (hw_prof.total_vram_bytes > 0ULL) ? (hw_prof.total_vram_bytes / 3ULL)
                                              : (2ULL << 30);
        const bool build_exceeds_vram = (total_build_rows > vram_budget / 40ULL);
        const bool benefit_ok =
            EvaluateStarZeroMatBenefit(hw_prof, eff_probe_rows, total_build_rows, S);
        if (build_exceeds_vram ||
            (!benefit_ok && (total_build_rows > 65536ULL || total_build_rows > eff_probe_rows))) {
            return false;
        }
    }

    // Build table column-binding index maps matching `join_build_probe_core.hip` exact layout.
    std::vector<uint32_t> bbase(S + 1u, 0u);
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t> > bind_to_owner;

    size_t combined = probe_table.columns.size();
    if (combined > UINT32_MAX || probe_table.bindings.size() > combined) return false;
    for (uint32_t s = 0u; s < S; ++s) {
        if (build_tables[s].columns.size() > UINT32_MAX - combined ||
            build_tables[s].bindings.size() > build_tables[s].columns.size()) {
            return false;
        }
        combined += build_tables[s].columns.size();
        for (size_t c = 0u; c < build_tables[s].bindings.size(); ++c) {
            bind_to_owner[PackSipBindingKey(build_tables[s].bindings[c])] =
                std::make_pair(s, static_cast<uint32_t>(c));
        }
    }
    for (size_t c = 0u; c < probe_table.bindings.size(); ++c) {
        bind_to_owner[PackSipBindingKey(probe_table.bindings[c])] =
            std::make_pair(S, static_cast<uint32_t>(c));
    }
    if (S == 1u && stages[0].join_node->join_conditions.size() > (UINT32_MAX - combined) / 2u) {
        return false;
    }

    auto prepare_key = [&](DeviceTable &table, uint32_t idx, const Expression &key) -> uint32_t {
        if (key.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            table.columns.push_back(CastColumnOnGpu(state, table.columns[idx], key.return_type));
            idx = static_cast<uint32_t>(table.columns.size() - 1u);
        }
        DeviceColumn &col = table.columns[idx];
        if (JoinNeedsFlatKey(col, state.device_id, false)) EnsureFlatOnGpu(col, state.device_id);
        return idx;
    };

    std::vector<std::vector<TenzzaJoinKeySpec> > stage_keys(S);
    std::vector<TenzzaJoinPlanDesc> stage_plans(S);
    for (uint32_t s = 0u; s < S; ++s) {
        const ExecNode &jn = *stages[s].join_node;
        std::memset(&stage_plans[s], 0, sizeof(TenzzaJoinPlanDesc));
        stage_plans[s].join_kind = static_cast<int32_t>(stages[s].join_kind);
        stage_plans[s].variant_hint = (S == 1u) ? join_variant_hint : TENZZA_JOIN_VARIANT_AUTO;
        stage_keys[s].resize(jn.join_conditions.size());
        uint32_t ndf_mask = 0u;

        for (size_t k = 0u; k < jn.join_conditions.size(); ++k) {
            const ExecJoinCondSpec &cond = jn.join_conditions[k];
            const Expression &bexpr = stages[s].build_is_left ? *cond.left : *cond.right;
            const Expression &pexpr = stages[s].build_is_left ? *cond.right : *cond.left;
            std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t> >::const_iterator bit =
                bind_to_owner.find(PackSipBindingKey(StarKeyInput(bexpr, S == 1u)->binding));
            std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t> >::const_iterator pit =
                bind_to_owner.find(PackSipBindingKey(StarKeyInput(pexpr, S == 1u)->binding));
            if (bit == bind_to_owner.end() || pit == bind_to_owner.end() ||
                bit->second.first != s) {
                return false;
            }
            const uint32_t p_owner = pit->second.first;
            if (p_owner != S && p_owner >= s) return false;
            DeviceTable &pt = (p_owner == S) ? probe_table : build_tables[p_owner];
            const uint32_t bi = prepare_key(build_tables[s], bit->second.second, bexpr);
            const uint32_t pi = prepare_key(pt, pit->second.second, pexpr);
            if (build_tables[s].columns[bi].dtype != pt.columns[pi].dtype) return false;

            TenzzaJoinKeySpec &ks = stage_keys[s][k];
            std::memset(&ks, 0, sizeof(ks));
            ks.build_col_idx = bi;
            ks.probe_col_idx = (p_owner == S)
                                   ? pi
                                   : (static_cast<uint32_t>(probe_table.columns.size()) +
                                      bbase[p_owner] + pi);
            ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
            if (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                ks.is_not_distinct_from = 1u;
                ndf_mask |= JoinNullSafeBit(k);
            }
        }
        bbase[s + 1u] = bbase[s] + static_cast<uint32_t>(build_tables[s].columns.size());
        stage_plans[s].num_keys = static_cast<uint32_t>(stage_keys[s].size());
        stage_plans[s].is_not_distinct_from_mask = ndf_mask;
        stage_plans[s].keys = &stage_keys[s][0];
    }

    // Build `TenzzaAggPlanDesc` over the combined column space [build_tables..., probe_table].
    const uint32_t total_combined_cols = bbase[S] + static_cast<uint32_t>(probe_table.columns.size());
    std::unordered_map<uint64_t, uint32_t> combined_bind_map;
    for (std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t> >::const_iterator kv =
             bind_to_owner.begin();
         kv != bind_to_owner.end(); ++kv) {
        combined_bind_map[kv->first] = bbase[kv->second.first] + kv->second.second;
    }

    const uint32_t nk = static_cast<uint32_t>(inlined_groups.size());
    const uint32_t na = static_cast<uint32_t>(agg_items.size());
    std::vector<TenzzaAggKeySpec> agg_key_specs(nk);
    std::vector<LoweredExprProgram> agg_key_progs(nk);
    std::vector<TenzzaDType> out_key_dtypes(nk, TENZZA_DTYPE_I64);
    std::vector<LogicalType> out_key_ltypes(nk, LogicalType::BIGINT);
    std::vector<unique_ptr<Expression> > deferred_compress_exprs(nk);
    uint64_t key_domain_cap = (nk > 0u) ? 1ULL : 0ULL;
    bool domain_cap_known = (nk > 0u);
    bool all_keys_from_builds = (nk > 0u);
    bool all_keys_from_probe = (nk > 0u);
    uint64_t build_key_domain_cap = (nk > 0u) ? 1ULL : 0ULL;

    LoweredExprProgram post_filter_lowered;
    TenzzaExprProgramDesc post_filter_prog_desc;
    std::memset(&post_filter_prog_desc, 0, sizeof(post_filter_prog_desc));
    if (post_filter_expr) {
        bool lowered_res = false;
        if (S == 1u) {
            lowered_res = TryLowerJoinResidualProgram(*post_filter_expr, build_tables[0],
                                                      probe_table, post_filter_prog_desc);
        }
        if (!lowered_res) {
            if (!LowerExprToCombinedMultiTableProg(*post_filter_expr, combined_bind_map,
                                                   total_combined_cols,
                                                   ExprLoweringSite::WHERE_FILTER,
                                                   post_filter_lowered) ||
                post_filter_lowered.program.output_dtype != TENZZA_DTYPE_BOOL) {
                return false;
            }
            post_filter_prog_desc = post_filter_lowered.program;
        }
        stage_plans[S - 1u].residual_expr_or_null = &post_filter_prog_desc;
    }

    for (uint32_t k = 0u; k < nk; ++k) {
        std::memset(&agg_key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        const BoundColumnRefExpression *unwrapped_cr = nullptr;
        uint64_t comp_cap = 0ULL;
        const bool is_unwrapped_comp =
            TryUnwrapBijectiveCompressIntegral(*inlined_groups[k], unwrapped_cr, comp_cap);
        const BoundColumnRefExpression *widened_cr = nullptr;
        if (!is_unwrapped_comp &&
            inlined_groups[k]->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            widened_cr = StarKeyInput(*inlined_groups[k], true);
        }
        const LogicalType &eff_ltype =
            is_unwrapped_comp
                ? unwrapped_cr->return_type
                : ((widened_cr != nullptr) ? widened_cr->return_type
                                           : inlined_groups[k]->return_type);
        if (!TryMapLogicalTypeToBridgeDType(eff_ltype, out_key_dtypes[k])) {
            return false;
        }
        out_key_ltypes[k] = eff_ltype;

        uint64_t k_dom = case_enum_dicts[k].active
                             ? (static_cast<uint64_t>(case_enum_dicts[k].dict_vals.size()) + 1ULL)
                             : (is_unwrapped_comp ? comp_cap : IntegralTypeDomainCap(eff_ltype));
        if (k_dom == 0ULL) {
            k_dom = IntegralTypeDomainCap(inlined_groups[k]->return_type);
        }
        if (k_dom == 0ULL) {
            domain_cap_known = false;
        } else if (domain_cap_known) {
            if (key_domain_cap > 1048576ULL / k_dom) {
                domain_cap_known = false;
            } else {
                key_domain_cap *= k_dom;
            }
        }

        const BoundColumnRefExpression *raw_cr = nullptr;
        if (is_unwrapped_comp) {
            raw_cr = unwrapped_cr;
        } else if (widened_cr != nullptr) {
            raw_cr = widened_cr;
        } else if (inlined_groups[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            raw_cr = &inlined_groups[k]->Cast<BoundColumnRefExpression>();
        }

        if (raw_cr != nullptr) {
            std::unordered_map<uint64_t, uint32_t>::const_iterator it =
                combined_bind_map.find(PackSipBindingKey(raw_cr->binding));
            if (it == combined_bind_map.end()) {
                return false;
            }
            agg_key_specs[k].col_idx = it->second;
            agg_key_specs[k].is_expr = 0u;
            if (is_unwrapped_comp) {
                unique_ptr<Expression> def_cp = inlined_groups[k]->Copy();
                BoundFunctionExpression &dfn = def_cp->Cast<BoundFunctionExpression>();
                dfn.children[0] = make_uniq<BoundColumnRefExpression>(
                    raw_cr->return_type, ColumnBinding(0, 0));
                deferred_compress_exprs[k] = std::move(def_cp);
            }
            std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t> >::const_iterator oit =
                bind_to_owner.find(PackSipBindingKey(raw_cr->binding));
            if (oit != bind_to_owner.end() && oit->second.first < S) {
                all_keys_from_probe = false;
                const uint64_t bcap = build_tables[oit->second.first].row_count + 1ULL;
                if (bcap > 0ULL && build_key_domain_cap <= 1048576ULL / bcap) {
                    build_key_domain_cap *= bcap;
                } else {
                    all_keys_from_builds = false;
                }
            } else {
                all_keys_from_builds = false;
                if (oit == bind_to_owner.end() || oit->second.first != S) {
                    all_keys_from_probe = false;
                }
            }
        } else {
            all_keys_from_builds = false;
            all_keys_from_probe = false;
            if (!LowerExprToCombinedMultiTableProg(*inlined_groups[k], combined_bind_map,
                                                   total_combined_cols,
                                                   ExprLoweringSite::GROUP_BY_KEY,
                                                   agg_key_progs[k])) {
                return false;
            }
            agg_key_specs[k].is_expr = 1u;
            agg_key_specs[k].expr_program_or_null = &agg_key_progs[k].program;
        }
    }

    std::vector<TenzzaAggSpec> agg_specs(na);
    std::vector<LoweredExprProgram> agg_val_progs(na);
    for (uint32_t a = 0u; a < na; ++a) {
        std::memset(&agg_specs[a], 0, sizeof(TenzzaAggSpec));
        agg_specs[a].agg_op = static_cast<int32_t>(agg_items[a].agg_op);
        if (agg_items[a].has_value_expr) {
            if (agg_items[a].value_expr->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr =
                    agg_items[a].value_expr->Cast<BoundColumnRefExpression>();
                std::unordered_map<uint64_t, uint32_t>::const_iterator it =
                    combined_bind_map.find(PackSipBindingKey(cr.binding));
                if (it == combined_bind_map.end()) {
                    return false;
                }
                agg_specs[a].value_col_idx = it->second;
                agg_specs[a].has_expr_input = 0u;
            } else {
                if (!LowerExprToCombinedMultiTableProg(*agg_items[a].value_expr, combined_bind_map,
                                                       total_combined_cols,
                                                       ExprLoweringSite::AGG_INPUT,
                                                       agg_val_progs[a])) {
                    return false;
                }
                agg_specs[a].has_expr_input = 1u;
                agg_specs[a].expr_input_or_null = &agg_val_progs[a].program;
            }
        }
    }

    // Dict-preserving Star-Join (B3): keep canonical VARCHAR_DICT_TRANSIENT join keys and
    // unreferenced payload columns zero-copy (`PrepareStageKeysHost` handles dict keys via
    // `encoding_kind = 5u`, and `BuildCombinedCols` only materializes referenced columns).
    if (state.device_id != 0) {
        for (uint32_t s = 0u; s < S; ++s) {
            for (size_t c = 0u; c < build_tables[s].columns.size(); ++c) {
                DeviceColumn &col = build_tables[s].columns[c];
                if (col.IsGpuColumnStoreRef()) {
                    EnsureFlatOnGpu(col, state.device_id);
                }
            }
        }
        for (size_t c = 0u; c < probe_table.columns.size(); ++c) {
            DeviceColumn &col = probe_table.columns[c];
            if (col.IsGpuColumnStoreRef()) {
                EnsureFlatOnGpu(col, state.device_id);
            }
        }
    } else {
        for (uint32_t s = 0u; s < S; ++s) {
            for (size_t c = 0u; c < build_tables[s].columns.size(); ++c) {
                DeviceColumn &col = build_tables[s].columns[c];
                if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) {
                    EnsureFlatOnGpu(col, state.device_id);
                }
            }
        }
        for (size_t c = 0u; c < probe_table.columns.size(); ++c) {
            DeviceColumn &col = probe_table.columns[c];
            if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(col, state.device_id);
            }
        }
    }

    std::vector<std::vector<TenzzaColumnView> > build_views_vec(S);
    std::vector<TenzzaTableDesc> build_descs(S);
    for (uint32_t s = 0u; s < S; ++s) {
        build_descs[s] = BuildTableDescAllowIndexedJoinAgg(build_tables[s], build_views_vec[s]);
    }
    std::vector<TenzzaColumnView> probe_views;
    const TenzzaTableDesc probe_desc = BuildTableDescAllowIndexedJoinAgg(probe_table, probe_views);

    // Optional L2-bounded SIP Bloom pushdown inside Star Join->Agg (gated by FP <= 50%).
    // Skip redundant post-probe bloom probing for any stage already pruned pre-probe (`applied == true`),
    // and reuse any unapplied pre-built bloom filter without rebuilding it.
    std::vector<std::unique_ptr<ScopedSipBloomFilter> > stage_blooms(S);
    if (state.forced_variant.empty() && !used_self_cse && probe_table.row_count > 0ULL &&
        api.join_bloom_build != nullptr) {
        for (uint32_t s = 0u; s < S; ++s) {
            if (pre_probe_bloom_applied[s] != 0u) {
                continue;
            }
            const uint64_t brows = build_tables[s].row_count;
            if (brows == 0ULL || stage_plans[s].num_keys == 0u ||
                stage_plans[s].num_keys > TENZZA_JOIN_MAX_KEYS) {
                continue;
            }
            if (brows <= 4096ULL) {
                continue;
            }
            const bool is_s1_small_inner =
                (S == 1u && stages[0].join_kind == TENZZA_JOIN_INNER && brows < 262144ULL);
            const bool worth_bloom =
                !is_s1_small_inner &&
                (eff_probe_rows >= brows * 2ULL || (brows >= 262144ULL && eff_probe_rows >= brows));
            if (!worth_bloom) {
                continue;
            }
            if (pre_probe_blooms[s] && stage_plans[s].num_keys == 1u &&
                stage_keys[s][0].build_col_idx == pre_probe_bloom_bcol[s]) {
                stage_plans[s].bloom_pushdown_or_null = &pre_probe_blooms[s]->handle;
                stage_blooms[s] = std::move(pre_probe_blooms[s]);
                continue;
            }
            std::unique_ptr<ScopedSipBloomFilter> bf(new ScopedSipBloomFilter());
            const int32_t brc = api.join_bloom_build(
                &build_descs[s], stage_plans[s].keys, stage_plans[s].num_keys, &bf->handle,
                state.device_id);
            if (brc == TENZZA_JOIN_OK) {
                bf->active = true;
                state.RecordKernelLaunch(1ULL);
                if (bf->handle.bloom_fp_pct <= 50u) {
                    stage_plans[s].bloom_pushdown_or_null = &bf->handle;
                    stage_blooms[s] = std::move(bf);
                }
            }
        }
    }

    TenzzaAggPlanDesc agg_plan;
    std::memset(&agg_plan, 0, sizeof(agg_plan));
    agg_plan.variant_hint =
        (nk == 0u) ? TENZZA_AGG_VARIANT_A0_TREE_RLE : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    agg_plan.num_keys = nk;
    agg_plan.num_aggs = na;
    agg_plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    agg_plan.ndv_hint = (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL)
                            ? agg_node.estimated_cardinality
                            : 0ULL;
    agg_plan.keys = (nk > 0u) ? &agg_key_specs[0] : nullptr;
    agg_plan.aggs = &agg_specs[0];
    agg_plan.d_global_filter_bitmask_or_null =
        probe_table.has_filter_bitmask ? probe_table.filter_bitmask.As<uint64_t>() : nullptr;

    stage_plans[S - 1u].enable_zero_mat_agg_sink = 1u;
    stage_plans[S - 1u].chained_agg_plan_or_null = &agg_plan;

    uint64_t gcap = 1ULL;
    if (nk > 0u) {
        // Cap NDV hint & initial group capacity using observed post-breaker probe/build rows
        // instead of trusting stale planner estimates (B2.2).
        uint64_t observed_ndv_cap = std::max<uint64_t>(1ULL, std::max<uint64_t>(eff_probe_rows, total_build_rows));
        if (all_keys_from_probe && eff_probe_rows > 0ULL) {
            observed_ndv_cap = eff_probe_rows;
        }
        if (all_keys_from_builds && build_key_domain_cap > 0ULL) {
            observed_ndv_cap = std::min<uint64_t>(observed_ndv_cap, build_key_domain_cap);
        }
        if (domain_cap_known && key_domain_cap > 0ULL) {
            observed_ndv_cap = std::min<uint64_t>(observed_ndv_cap, key_domain_cap);
        }
        if (agg_plan.ndv_hint > 0ULL) {
            agg_plan.ndv_hint = std::min<uint64_t>(agg_plan.ndv_hint, observed_ndv_cap);
        }
        const uint64_t upper_cap_limit =
            (observed_ndv_cap > 1048576ULL)
                ? ops_detail::ComputeSafeHighCardGroupCap(
                      state.device_id, observed_ndv_cap, agg_plan.ndv_hint, false, nk, na,
                      true, static_cast<uint64_t>(nk + na) * 16ULL, 4194304ULL, 64ULL)
                : 1048576ULL;
        const uint64_t hint_cap =
            (agg_plan.ndv_hint > 0ULL) ? std::min<uint64_t>(upper_cap_limit, agg_plan.ndv_hint * 2ULL)
                                       : 4096ULL;
        uint64_t upper_bound =
            std::min<uint64_t>(upper_cap_limit, std::max<uint64_t>(64ULL, observed_ndv_cap));
        if (S == 1u && build_tables[0].row_count <= 4096ULL) {
            upper_bound = std::min<uint64_t>(upper_bound, 65536ULL);
        }
        const uint64_t floor_cap = std::min<uint64_t>(upper_bound, 1024ULL);
        gcap = std::max<uint64_t>(std::max<uint64_t>(64ULL, floor_cap),
                                  std::min<uint64_t>(upper_bound, hint_cap));
        agg_plan.ndv_hint = std::min<uint64_t>(agg_plan.ndv_hint, gcap);
    }
    std::vector<uint64_t> key_vcaps(nk, 4096ULL);

    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc agg_res;
    TenzzaJoinResultDesc join_res;
    std::memset(&agg_res, 0, sizeof(agg_res));
    std::memset(&join_res, 0, sizeof(join_res));

    // M5 Routing Hook C: for 1-stage INNER/LEFT/SEMI/ANTI/MARK join->agg sinks, try
    // `tenzza_join_partitioned_zeromat_eval` FIRST (setting TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT
    // when build working set exceeds L2 / 2, or broadcast zero-mat when smaller), falling back
    // seamlessly to `join_core_eval` / materialized join+agg on TENZZA_ERR_UNSUPPORTED.
    if (nk > 0u && !state.disable_specializations &&
        (state.forced_variant.empty() || state.forced_variant == "agg.l2_radix" ||
         forced_part_zeromat)) {
        uint32_t slot_bytes = 16u + na * 16u;
        for (uint32_t k = 0u; k < nk; ++k) {
            slot_bytes += (out_key_dtypes[k] == TENZZA_DTYPE_VARCHAR)
                              ? 16u
                              : static_cast<uint32_t>(
                                    std::max<size_t>(4u, DTypeElementBytes(out_key_dtypes[k])));
        }
        if (state.forced_variant == "agg.l2_radix") {
            agg_plan.variant_hint = TENZZA_AGG_VARIANT_L2_RADIX;
        }
        (void)slot_bytes;
    }
    // Deliverable 3 fast path for 1-stage pure-equi SEMI/ANTI -> AGGREGATE:
    //   1. Ungrouped COUNT(*) only: skip partitioned_zeromat so join_core_eval routes directly
    //      into TryExecuteSemiDedupHashSet COUNT-ONLY mode (zero bitmask or row-ID writes).
    //   2. Grouped / general aggs over SEMI/ANTI on medium/large builds (>= 4096 rows):
    //      evaluate the SEMI/ANTI filter via join_core_eval BITMASK_OUT (hitting Tier-1/Tier-2
    //      L2-partitioned TryExecuteSemiDedupHashSet!), attach the compact 1-bit/row mask onto
    //      zero-copy StoreRef `probe_table`, and run native GPU `RunGroupedAggWithRetry`!
    const bool is_s1_semi_anti_dedup_eligible = [&]() {
        if (S != 1u || post_filter_expr != nullptr || forced_part_zeromat ||
            (stages[0].join_kind != TENZZA_JOIN_SEMI && stages[0].join_kind != TENZZA_JOIN_ANTI) ||
            build_tables[0].row_count < 4096ULL || probe_table.row_count == 0ULL ||
            probe_table.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
            stage_keys[0].empty() || stage_keys[0].size() > 2u) {
            return false;
        }
        const bool one_varchar =
            (stage_keys[0].size() == 1u &&
             build_tables[0].columns[stage_keys[0][0].build_col_idx].dtype == TENZZA_DTYPE_VARCHAR);
        if (!one_varchar) {
            for (size_t k = 0u; k < stage_keys[0].size(); ++k) {
                const TenzzaDType dt = build_tables[0].columns[stage_keys[0][k].build_col_idx].dtype;
                if (!((dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) ||
                      dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32 ||
                      dt == TENZZA_DTYPE_F64)) {
                    return false;
                }
            }
        }
        return true;
    }();
    bool is_ungrouped_count_star_only = (nk == 0u && na > 0u);
    for (uint32_t a = 0u; is_ungrouped_count_star_only && a < na; ++a) {
        if (agg_items[a].agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            is_ungrouped_count_star_only = false;
        }
    }

    if (is_s1_semi_anti_dedup_eligible && !is_ungrouped_count_star_only &&
        !state.disable_specializations &&
        (state.forced_variant.empty() || state.forced_variant == "agg.l2_radix" ||
         state.forced_variant == "agg.a4_global_hash" ||
         (state.forced_variant == "agg.a0_tree_rle" && nk == 0u))) {
        DeviceBuffer d_semi_bitmask;
        if (probe_table.has_filter_bitmask) {
            d_semi_bitmask = IntersectBitmasksOnGpu(probe_table.filter_bitmask,
                                                    probe_table.filter_bitmask,
                                                    probe_table.row_count, state.device_id);
        } else {
            d_semi_bitmask.Allocate(BitmaskWordCount(probe_table.row_count) * sizeof(uint64_t),
                                    state.device_id);
        }
        TenzzaJoinPlanDesc bm_plan = stage_plans[0];
        bm_plan.variant_hint = TENZZA_JOIN_VARIANT_AUTO;
        bm_plan.enable_zero_mat_agg_sink = 0u;
        bm_plan.chained_agg_plan_or_null = nullptr;
        bm_plan.plan_flags = TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
        if (probe_table.has_filter_bitmask) {
            bm_plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
        }
        TenzzaJoinResultDesc bm_res;
        std::memset(&bm_res, 0, sizeof(bm_res));
        bm_res.d_mark_valid_bits_out = d_semi_bitmask.As<uint64_t>();
        const int32_t bm_rc = api.join_core_eval(&build_descs[0], &probe_desc, &bm_plan, &bm_res,
                                                 state.device_id);
        if (bm_rc == TENZZA_JOIN_OK) {
            RecordExecutedJoinVariant(state, bm_res.executed_variant);
            state.RecordKernelLaunch(1ULL);
            const uint64_t surv_n = bm_res.out_match_count;
            if (surv_n == 0ULL) {
                return finish_empty_star_agg();
            }
            if (surv_n < probe_table.row_count) {
                probe_table.has_filter_bitmask = true;
                probe_table.filter_bitmask = std::move(d_semi_bitmask);
                probe_table.has_filter_surviving_count = true;
                probe_table.filter_surviving_count = surv_n;
                probe_table.filter_surviving_row_ids.Reset();
            } else {
                probe_table.has_filter_bitmask = false;
                probe_table.filter_bitmask.Reset();
                probe_table.has_filter_surviving_count = false;
                probe_table.filter_surviving_count = 0ULL;
                probe_table.filter_surviving_row_ids.Reset();
            }

            if (probe_table.has_filter_bitmask) {
                bool need_err_compact = false;
                for (uint32_t k = 0u; k < nk && !need_err_compact; ++k) {
                    if (inlined_groups[k] && ExprContainsErrorFunction(*inlined_groups[k])) {
                        need_err_compact = true;
                    }
                }
                for (uint32_t a = 0u; a < na && !need_err_compact; ++a) {
                    if (agg_items[a].has_value_expr && agg_items[a].value_expr &&
                        ExprContainsErrorFunction(*agg_items[a].value_expr)) {
                        need_err_compact = true;
                    }
                }
                if (need_err_compact) {
                    EnsureCompactedOnGpu(probe_table, state.device_id);
                    if (probe_table.row_count == 0ULL) {
                        return finish_empty_star_agg();
                    }
                }
            }

            // Build `work_table` directly on masked zero-copy `probe_table` (compact on retry if
            // any key/agg expression throws on a masked-out row).
            DeviceTable agg_work;
            std::vector<TenzzaAggKeySpec> m_kspecs(nk);
            std::vector<TenzzaAggSpec> m_aspecs(na);
            std::vector<LogicalType> m_atypes(na);
            std::vector<TenzzaDType> m_adtypes(na);
            std::vector<uint64_t> m_avcaps(na, 0ULL);
            for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
                try {
                    agg_work = DeviceTable();
                    agg_work.row_count = probe_table.row_count;
                    agg_work.device_id = state.device_id;
                    ops_detail::ShareFilterBitmaskMeta(probe_table, agg_work);
                    agg_work.columns.reserve(nk + na);
                    for (uint32_t k = 0u; k < nk; ++k) {
                        std::memset(&m_kspecs[k], 0, sizeof(TenzzaAggKeySpec));
                        m_kspecs[k].col_idx = static_cast<uint32_t>(agg_work.columns.size());
                        agg_work.columns.push_back(EvaluateExprOnGpu(
                            state, probe_table, *inlined_groups[k], ExprLoweringSite::GROUP_BY_KEY));
                    }
                    for (uint32_t a = 0u; a < na; ++a) {
                        std::memset(&m_aspecs[a], 0, sizeof(TenzzaAggSpec));
                        m_aspecs[a].agg_op = static_cast<int32_t>(agg_items[a].agg_op);
                        if (agg_items[a].has_value_expr) {
                            m_aspecs[a].value_col_idx =
                                static_cast<uint32_t>(agg_work.columns.size());
                            agg_work.columns.push_back(EvaluateExprOnGpu(
                                state, probe_table, *agg_items[a].value_expr,
                                ExprLoweringSite::AGG_INPUT));
                        }
                        m_atypes[a] = agg_items[a].return_type;
                        m_adtypes[a] = agg_items[a].kernel_out_dtype;
                        m_avcaps[a] = (m_adtypes[a] == TENZZA_DTYPE_VARCHAR) ? 4096ULL : 0ULL;
                    }
                    break;
                } catch (const OutOfRangeException &) {
                    if (eval_pass == 0 && probe_table.has_filter_bitmask) {
                        EnsureCompactedOnGpu(probe_table, state.device_id);
                        if (probe_table.row_count == 0ULL) return finish_empty_star_agg();
                        continue;
                    }
                    throw;
                } catch (const ConversionException &) {
                    if (eval_pass == 0 && probe_table.has_filter_bitmask) {
                        EnsureCompactedOnGpu(probe_table, state.device_id);
                        if (probe_table.row_count == 0ULL) return finish_empty_star_agg();
                        continue;
                    }
                    throw;
                }
            }

            for (size_t c = 0u; c < agg_work.columns.size(); ++c) {
                DeviceColumn &col = agg_work.columns[c];
                if (col.IsNativeNested()) {
                    col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
                } else if (col.IsTransientDict()) {
                    col = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
                } else if (col.IsIndexedStoreRef()) {
                    col = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
                } else if (col.IsStoreRef() &&
                           (state.device_id != 0 || col.dtype == TENZZA_DTYPE_I128)) {
                    EnsureFlatOnGpu(col, state.device_id);
                }
            }

            ops_detail::GroupedAggExecOptions gopts;
            gopts.estimated_ndv = agg_plan.ndv_hint;
            int32_t agg_vhint = TENZZA_AGG_VARIANT_AUTO;
            if (state.forced_variant == "agg.l2_radix") {
                agg_vhint = TENZZA_AGG_VARIANT_L2_RADIX;
            } else if (state.forced_variant == "agg.a4_global_hash") {
                agg_vhint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
            } else if (state.forced_variant == "agg.a0_tree_rle") {
                agg_vhint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
            }
            DeviceBuffer d_rep;
            std::vector<DeviceColumn> m_okeys;
            std::vector<DeviceColumn> m_oaggs;
            TenzzaAggResultDesc m_res;
            std::memset(&m_res, 0, sizeof(m_res));
            ops_detail::RunGroupedAggWithRetry(state, agg_work, m_kspecs, m_aspecs, m_atypes,
                                               m_adtypes, m_avcaps, agg_vhint, true, &gopts, d_rep,
                                               m_okeys, m_oaggs, m_res);

            DeviceTable res;
            res.row_count = m_res.out_num_groups;
            res.device_id = state.device_id;
            res.bindings = agg_node.output_bindings;
            res.columns.reserve(nk + na);
            for (uint32_t k = 0u; k < nk; ++k) {
                if (case_enum_dicts[k].active) {
                    m_okeys[k] = RemapCaseEnumKeyColumnToVarchar(
                        state, m_okeys[k], case_enum_dicts[k].dict_vals,
                        case_enum_dicts[k].orig_type);
                }
                if (k < agg_node.output_types.size() &&
                    m_okeys[k].logical_type != agg_node.output_types[k]) {
                    m_okeys[k] = CastColumnOnGpu(state, m_okeys[k], agg_node.output_types[k]);
                }
                res.columns.push_back(std::move(m_okeys[k]));
            }
            for (uint32_t a = 0u; a < na; ++a) {
                DeviceColumn acol = std::move(m_oaggs[a]);
                if (agg_items[a].decimal_post_scale > 0u && res.row_count > 0ULL) {
                    acol = ScaleDecimalF64OnGpu(state, acol, agg_items[a].decimal_post_scale);
                }
                TenzzaDType expected_dt = acol.dtype;
                TryMapLogicalTypeToBridgeDType(agg_items[a].return_type, expected_dt);
                if (acol.dtype != expected_dt) {
                    acol = CastColumnOnGpu(state, acol, agg_items[a].return_type);
                } else {
                    acol.logical_type = agg_items[a].return_type;
                }
                res.columns.push_back(std::move(acol));
            }
            out_table = std::move(res);
            return true;
        }
        if (bm_rc != TENZZA_JOIN_ERR_UNSUPPORTED) {
            ThrowOnJoinStatus(bm_rc);
        }
    }

    bool try_part_zeromat = false;
    TenzzaJoinPlanDesc part_zm_plan = stage_plans[0];
    // Preserve O(|dict|) dict_pp_mode == 4 pre-probe inside join_core_eval for 1-stage
    // single-VARCHAR-key joins on compressed store-ref probe columns with small builds.
    const bool prefer_dict_preprobe_core =
        (S == 1u) && (stage_keys[0].size() == 1u) && (build_tables[0].row_count <= 65536ULL) &&
        (probe_table.row_count >= 16384ULL) &&
        (stage_keys[0][0].probe_col_idx < probe_table.columns.size()) &&
        (probe_table.columns[stage_keys[0][0].probe_col_idx].dtype == TENZZA_DTYPE_VARCHAR) &&
        (probe_table.columns[stage_keys[0][0].probe_col_idx].storage_kind ==
             TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         probe_table.columns[stage_keys[0][0].probe_col_idx].storage_kind ==
             TENZZA_STORAGE_VARCHAR_DICT_REF);
    if ((S == 1u) && !state.disable_specializations && api.HasJoinPartitionedZeroMat() &&
        !(is_s1_semi_anti_dedup_eligible && is_ungrouped_count_star_only) &&
        !(prefer_dict_preprobe_core && !forced_part_zeromat &&
          stage_plans[0].join_kind != TENZZA_JOIN_MARK) &&
        (state.forced_variant.empty() || forced_part_zeromat ||
         state.forced_variant == "agg.l2_radix")) {
        uint32_t build_row_bytes = 16u;
        for (size_t c = 0u; c < build_tables[0].columns.size(); ++c) {
            const TenzzaDType bdt = build_tables[0].columns[c].dtype;
            build_row_bytes += (bdt == TENZZA_DTYPE_VARCHAR)
                                   ? 24u
                                   : static_cast<uint32_t>(
                                         std::max<size_t>(1u, DTypeElementBytes(bdt)));
        }
        const bool need_part = ShouldUsePartitionedZeroMatJoin(
            hw_prof, build_tables[0].row_count, build_row_bytes, eff_probe_rows);
        if (forced_part_zeromat || need_part) {
            part_zm_plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT;
            if (part_zm_plan.partition_bits == 0u && build_tables[0].row_count > 0ULL) {
                part_zm_plan.partition_bits = SelectAdaptiveL2RadixPartBits(
                    hw_prof, build_tables[0].row_count, build_row_bytes, 4u, 8u);
            }
            try_part_zeromat = true;
        } else if (stage_plans[0].join_kind == TENZZA_JOIN_MARK) {
            try_part_zeromat = true;
        }
    }

    bool dispatched_ok = false;
    bool used_part_zeromat = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        out_key_cols.clear();
        out_key_cols.reserve(nk);
        std::vector<TenzzaColumnView> out_key_views(nk);
        for (uint32_t k = 0u; k < nk; ++k) {
            const uint64_t vc = (out_key_dtypes[k] == TENZZA_DTYPE_VARCHAR) ? key_vcaps[k] : 0ULL;
            out_key_cols.push_back(AllocateDeviceColumn(out_key_ltypes[k],
                                                        out_key_dtypes[k], gcap, vc, true,
                                                        state.device_id));
            out_key_views[k] = out_key_cols[k].MakeMutableView();
        }

        out_agg_cols.clear();
        out_agg_cols.reserve(na);
        std::vector<TenzzaColumnView> out_agg_views(na);
        for (uint32_t a = 0u; a < na; ++a) {
            out_agg_cols.push_back(AllocateDeviceColumn(agg_items[a].return_type,
                                                        agg_items[a].kernel_out_dtype, gcap, 0ULL,
                                                        true, state.device_id));
            out_agg_views[a] = out_agg_cols[a].MakeMutableView();
        }

        std::memset(&agg_res, 0, sizeof(agg_res));
        agg_res.capacity_groups = gcap;
        agg_res.out_key_cols = (nk > 0u) ? &out_key_views[0] : nullptr;
        agg_res.out_agg_cols = &out_agg_views[0];

        std::memset(&join_res, 0, sizeof(join_res));
        join_res.chained_agg_result_or_null = &agg_res;

        int32_t rc = TENZZA_JOIN_ERR_UNSUPPORTED;
        if (try_part_zeromat) {
            rc = api.join_partitioned_zeromat_eval(&build_descs[0], &probe_desc, &part_zm_plan,
                                                   &agg_plan, &agg_res, state.device_id);
            if (rc == TENZZA_JOIN_OK) {
                used_part_zeromat = true;
            } else if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) {
                if (forced_part_zeromat) {
                    return false;
                }
                try_part_zeromat = false;
            }
        }
        if (!used_part_zeromat && rc == TENZZA_JOIN_ERR_UNSUPPORTED) {
            for (uint32_t s = 0u; s < S; ++s) {
                if (stages[s].join_kind == TENZZA_JOIN_MARK) {
                    return false;
                }
            }
            if (agg_plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX &&
                state.forced_variant.empty()) {
                agg_plan.variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
            }
            rc = (S == 1u)
                     ? api.join_core_eval(&build_descs[0], &probe_desc, &stage_plans[0], &join_res,
                                          state.device_id)
                     : api.join_chained_probe(&build_descs[0], S, &probe_desc, &stage_plans[0],
                                              &join_res, state.device_id);
        }
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            bool grew = false;
            if (nk > 0u && agg_res.out_num_groups > gcap) {
                gcap = std::max<uint64_t>(agg_res.out_num_groups, gcap * 2ULL);
                grew = true;
            }
            for (uint32_t k = 0u; k < nk; ++k) {
                if (out_key_dtypes[k] == TENZZA_DTYPE_VARCHAR && out_key_views[k].byte_count > key_vcaps[k]) {
                    key_vcaps[k] = std::max<uint64_t>(out_key_views[k].byte_count, key_vcaps[k] * 2ULL);
                    grew = true;
                }
            }
            if (!grew) gcap *= 2ULL;
            continue;
        }
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) return false;
        if (rc != TENZZA_JOIN_OK) ThrowOnJoinStatus(rc);

        for (uint32_t k = 0u; k < nk; ++k) {
            out_key_cols[k].row_count = out_key_views[k].row_count;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
        }
        for (uint32_t a = 0u; a < na; ++a) {
            out_agg_cols[a].row_count = out_agg_views[a].row_count;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
        }
        dispatched_ok = true;
        break;
    }

    if (!dispatched_ok) {
        return false;
    }

    if (used_part_zeromat) {
        state.RecordVariant("join.partitioned_zeromat", "hash_join_partitioned_zeromat");
    } else {
        RecordExecutedJoinVariant(state, join_res.executed_variant);
    }
    if (nk == 0u) {
        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    } else if (agg_res.executed_variant == TENZZA_AGG_VARIANT_L2_RADIX) {
        state.RecordVariant("agg.l2_radix", "grouped_agg_l2_radix");
    } else if (agg_res.executed_variant == TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT) {
        state.RecordVariant("agg.l2_radix_bitmask_distinct", "grouped_agg_l2_radix_bitmask");
    } else {
        state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
    }
    state.RecordKernelLaunch(1ULL);

    DeviceTable res;
    res.row_count = agg_res.out_num_groups;
    res.device_id = state.device_id;
    res.bindings = agg_node.output_bindings;
    res.columns.reserve(nk + na);

    for (uint32_t k = 0u; k < nk; ++k) {
        if (case_enum_dicts[k].active) {
            out_key_cols[k] = RemapCaseEnumKeyColumnToVarchar(
                state, out_key_cols[k], case_enum_dicts[k].dict_vals,
                case_enum_dicts[k].orig_type);
        } else if (deferred_compress_exprs[k]) {
            if (res.row_count == 0ULL) {
                TenzzaDType cdt = TENZZA_DTYPE_U8;
                TryMapLogicalTypeToBridgeDType(deferred_compress_exprs[k]->return_type, cdt);
                out_key_cols[k] = AllocateDeviceColumn(deferred_compress_exprs[k]->return_type,
                                                       cdt, 0ULL, 0ULL, true, state.device_id);
            } else {
                DeviceTable single_tbl;
                single_tbl.row_count = res.row_count;
                single_tbl.device_id = state.device_id;
                single_tbl.bindings.push_back(ColumnBinding(0, 0));
                single_tbl.columns.push_back(std::move(out_key_cols[k]));
                out_key_cols[k] = EvaluateExprOnGpu(state, single_tbl, *deferred_compress_exprs[k],
                                                    ExprLoweringSite::GROUP_BY_KEY);
            }
        }
        if (k < agg_node.output_types.size() &&
            out_key_cols[k].logical_type != agg_node.output_types[k]) {
            out_key_cols[k] = CastColumnOnGpu(state, out_key_cols[k], agg_node.output_types[k]);
        }
        res.columns.push_back(std::move(out_key_cols[k]));
    }
    for (uint32_t a = 0u; a < na; ++a) {
        DeviceColumn acol = std::move(out_agg_cols[a]);
        if (agg_items[a].decimal_post_scale > 0u && res.row_count > 0ULL) {
            acol = ScaleDecimalF64OnGpu(state, acol, agg_items[a].decimal_post_scale);
        }
        TenzzaDType expected_dt = acol.dtype;
        TryMapLogicalTypeToBridgeDType(agg_items[a].return_type, expected_dt);
        if (acol.dtype != expected_dt) {
            acol = CastColumnOnGpu(state, acol, agg_items[a].return_type);
        } else {
            acol.logical_type = agg_items[a].return_type;
        }
        res.columns.push_back(std::move(acol));
    }

    out_table = std::move(res);
    return true;
}

// ============================================================================
// F13: Scalar Subquery Error Guard, Constant Folding, & 2-Stage GPU Agg
// ============================================================================

namespace {

bool SubstituteScalarRefsInExpr(unique_ptr<Expression> &expr_ptr,
                                const std::unordered_map<uint64_t, Value> &scalar_map) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, Value>::const_iterator it =
            scalar_map.find(PackSipBindingKey(cr.binding));
        if (it != scalar_map.end()) {
            Value v = it->second;
            if (v.type() != cr.return_type) {
                v = v.IsNull() ? Value(cr.return_type) : v.DefaultCastAs(cr.return_type);
            }
            expr_ptr = make_uniq<BoundConstantExpression>(std::move(v));
        }
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !SubstituteScalarRefsInExpr(child, scalar_map)) {
            ok = false;
        }
    });
    return ok;
}

DeviceColumn MakeScalarBroadcastColumn(const Value &val, const LogicalType &ltype,
                                          uint64_t row_count, int32_t device_id) {
    if (val.IsNull()) {
        return MakeAllNullColumnOnGpu(ltype, row_count, device_id);
    }
    return MakeConstantColumnOnGpu(val, ltype, row_count, device_id);
}

void AppendScalarBroadcastProjectedCols(const DeviceTable &scalar_tbl,
                                        const std::vector<Value> &scalar_vals,
                                        const vector<idx_t> &proj_map, uint64_t out_rows,
                                        int32_t device_id, DeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0u; c < scalar_tbl.columns.size(); ++c) {
            dst.columns.push_back(MakeScalarBroadcastColumn(
                scalar_vals[c], scalar_tbl.columns[c].logical_type, out_rows, device_id));
        }
    } else {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            const idx_t c = proj_map[i];
            dst.columns.push_back(MakeScalarBroadcastColumn(
                scalar_vals[c], scalar_tbl.columns[c].logical_type, out_rows, device_id));
        }
    }
}

} // namespace

bool TryExecuteScalarSubqueryErrorGuardProjection(ExecRuntimeState &state,
                                                  const ExecNode &proj_node,
                                                  DeviceTable &out_table) {
    if (proj_node.kind != ExecNodeKind::PROJECTION ||
        !proj_node.is_scalar_subquery_error_guard || proj_node.children.size() != 1u ||
        !proj_node.children[0]) {
        return false;
    }

    DeviceTable agg_in = ExecuteExecNode(state, *proj_node.children[0]);
    EnsureHostTableUploadedToGpu(state, agg_in);
    EnsureCompactedOnGpu(agg_in, state.device_id);

    if (agg_in.row_count != 1ULL ||
        proj_node.scalar_guard_count_agg_idx >= agg_in.columns.size() ||
        proj_node.scalar_guard_first_agg_idx >= agg_in.columns.size() ||
        proj_node.scalar_guard_output_expr_idx >= proj_node.expressions.size()) {
        return false;
    }

    const DeviceColumn &cnt_col = agg_in.columns[proj_node.scalar_guard_count_agg_idx];
    Vector cnt_vec(cnt_col.logical_type, 1u);
    DownloadColumnToVector(cnt_col, 0ULL, 1ULL, state.device_id, cnt_vec);
    const Value cnt_val = cnt_vec.GetValue(0);
    const int64_t row_cnt =
        cnt_val.IsNull() ? 0LL : cnt_val.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();

    if (row_cnt > 1LL) {
        const std::string msg =
            proj_node.scalar_guard_error_message.empty()
                ? "More than one row returned by a subquery used as an expression"
                : proj_node.scalar_guard_error_message;
        throw InvalidInputException(msg);
    }

    DeviceTable res;
    res.row_count = 1ULL;
    res.device_id = state.device_id;
    res.bindings = proj_node.output_bindings;
    res.columns.reserve(proj_node.expressions.size());
    for (size_t e = 0u; e < proj_node.expressions.size(); ++e) {
        if (e == static_cast<size_t>(proj_node.scalar_guard_output_expr_idx)) {
            DeviceColumn fc = ShareColumn(agg_in.columns[proj_node.scalar_guard_first_agg_idx]);
            if (e < proj_node.output_types.size() &&
                fc.logical_type != proj_node.output_types[e]) {
                fc = CastColumnOnGpu(state, fc, proj_node.output_types[e]);
            }
            res.columns.push_back(std::move(fc));
        } else {
            CheckNonBinaryCollationOrThrow(*proj_node.expressions[e]);
            DeviceColumn ec = EvaluateExprOnGpu(state, agg_in, *proj_node.expressions[e],
                                                   ExprLoweringSite::PROJECTION);
            if (e < proj_node.output_types.size() &&
                ec.logical_type != proj_node.output_types[e]) {
                ec = CastColumnOnGpu(state, ec, proj_node.output_types[e]);
            }
            res.columns.push_back(std::move(ec));
        }
    }
    out_table = std::move(res);
    return true;
}

bool TryExecuteScalarSubqueryJoinRhs(ExecRuntimeState &state, const ExecNode &join_node,
                                     DeviceTable &out_table) {
    if (!join_node.has_scalar_subquery_rhs || join_node.children.size() != 2u ||
        !join_node.children[0] || !join_node.children[1] ||
        join_node.scalar_subquery_child_idx >= 2u) {
        return false;
    }
    int32_t forced_join = TENZZA_JOIN_VARIANT_AUTO;
    if (TryParseForcedJoinVariant(state.forced_variant, forced_join)) {
        return false;
    }

    const uint32_t scalar_idx = join_node.scalar_subquery_child_idx;
    const uint32_t probe_idx = 1u - scalar_idx;

    DeviceTable scalar_tbl = ExecuteExecNode(state, *join_node.children[scalar_idx]);
    EnsureHostTableUploadedToGpu(state, scalar_tbl);
    EnsureCompactedOnGpu(scalar_tbl, state.device_id);

    auto fallback_with_eval_scalar = [&]() -> bool {
        DeviceTable probe_tbl = ExecuteExecNode(state, *join_node.children[probe_idx]);
        EnsureHostTableUploadedToGpu(state, probe_tbl);
        EnsureCompactedOnGpu(probe_tbl, state.device_id);
        if (scalar_idx == 1u) {
            out_table = ExecuteJoinOnTables(state, join_node, probe_tbl, scalar_tbl);
        } else {
            out_table = ExecuteJoinOnTables(state, join_node, scalar_tbl, probe_tbl);
        }
        return true;
    };

    if (scalar_tbl.row_count > 1ULL) {
        if (join_node.join_type == JoinType::SINGLE && join_node.join_conditions.empty() &&
            !join_node.join_predicate) {
            throw InvalidInputException(
                "More than one row returned by a subquery used as an expression");
        }
        return fallback_with_eval_scalar();
    }

    auto append_all_null_scalar = [&](DeviceTable &dst, uint64_t rows) {
        if (join_node.right_projection_map.empty()) {
            for (size_t c = 0u; c < scalar_tbl.columns.size(); ++c) {
                dst.columns.push_back(MakeAllNullColumnOnGpu(scalar_tbl.columns[c].logical_type,
                                                             rows, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < join_node.right_projection_map.size(); ++i) {
                dst.columns.push_back(MakeAllNullColumnOnGpu(
                    scalar_tbl.columns[join_node.right_projection_map[i]].logical_type, rows,
                    state.device_id));
            }
        }
    };

    if (scalar_tbl.row_count == 0ULL) {
        if ((join_node.kind == ExecNodeKind::CROSS_PRODUCT ||
             join_node.join_type == JoinType::INNER ||
             (join_node.join_type == JoinType::SEMI && scalar_idx == 1u) ||
             (join_node.join_type == JoinType::RIGHT_SEMI && scalar_idx == 0u)) &&
            !NodeSubtreeContainsErrorFunc(*join_node.children[probe_idx])) {
            out_table = MakeEmptySipTable(join_node.output_types, join_node.output_bindings,
                                          state.device_id);
            return true;
        }
        if ((join_node.join_type == JoinType::SINGLE || join_node.join_type == JoinType::LEFT) &&
            scalar_idx == 1u) {
            DeviceTable probe_tbl = ExecuteExecNode(state, *join_node.children[0]);
            EnsureHostTableUploadedToGpu(state, probe_tbl);
            EnsureCompactedOnGpu(probe_tbl, state.device_id);
            DeviceTable res;
            res.row_count = probe_tbl.row_count;
            res.device_id = state.device_id;
            res.bindings = join_node.output_bindings;
            AppendSideProjectedCols(probe_tbl, join_node.left_projection_map, res);
            append_all_null_scalar(res, probe_tbl.row_count);
            out_table = std::move(res);
            return true;
        }
        return fallback_with_eval_scalar();
    }

    std::vector<Value> scalar_vals;
    if (!DownloadSingleRowValues(state, scalar_tbl, scalar_vals)) {
        return fallback_with_eval_scalar();
    }

    const bool is_unconditional =
        (join_node.kind == ExecNodeKind::CROSS_PRODUCT) ||
        (join_node.join_conditions.empty() && !join_node.join_predicate);

    if (is_unconditional &&
        (join_node.join_type == JoinType::INNER || join_node.join_type == JoinType::LEFT ||
         join_node.join_type == JoinType::SINGLE || join_node.join_type == JoinType::RIGHT ||
         join_node.join_type == JoinType::OUTER)) {
        DeviceTable probe_tbl = ExecuteExecNode(state, *join_node.children[probe_idx]);
        EnsureHostTableUploadedToGpu(state, probe_tbl);
        EnsureCompactedOnGpu(probe_tbl, state.device_id);

        if (probe_tbl.row_count == 0ULL &&
            (join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::OUTER)) {
            return fallback_with_eval_scalar();
        }

        DeviceTable res;
        res.row_count = probe_tbl.row_count;
        res.device_id = state.device_id;
        res.bindings = join_node.output_bindings;
        if (scalar_idx == 1u) {
            AppendSideProjectedCols(probe_tbl, join_node.left_projection_map, res);
            AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals,
                                               join_node.right_projection_map, probe_tbl.row_count,
                                               state.device_id, res);
        } else {
            AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals,
                                               join_node.left_projection_map, probe_tbl.row_count,
                                               state.device_id, res);
            AppendSideProjectedCols(probe_tbl, join_node.right_projection_map, res);
        }
        out_table = std::move(res);
        return true;
    }

    const bool is_semi_probe =
        (join_node.join_type == JoinType::SEMI && scalar_idx == 1u) ||
        (join_node.join_type == JoinType::RIGHT_SEMI && scalar_idx == 0u);
    if (join_node.join_type != JoinType::INNER && !is_semi_probe) {
        return fallback_with_eval_scalar();
    }

    std::unordered_map<uint64_t, Value> scalar_map;
    scalar_map.reserve(scalar_tbl.bindings.size());
    for (size_t c = 0u; c < scalar_tbl.bindings.size() && c < scalar_vals.size(); ++c) {
        scalar_map[PackSipBindingKey(scalar_tbl.bindings[c])] = scalar_vals[c];
    }

    vector<unique_ptr<Expression> > folded_preds;
    bool provably_false = false;
    for (size_t k = 0u; k < join_node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (!cond.left || !cond.right) {
            return fallback_with_eval_scalar();
        }
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);
        unique_ptr<Expression> lc = cond.left->Copy();
        unique_ptr<Expression> rc = cond.right->Copy();
        if (!SubstituteScalarRefsInExpr(lc, scalar_map) ||
            !SubstituteScalarRefsInExpr(rc, scalar_map)) {
            return fallback_with_eval_scalar();
        }
        if (cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM &&
            cond.comparison != ExpressionType::COMPARE_DISTINCT_FROM) {
            const bool l_null =
                (lc->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 lc->Cast<BoundConstantExpression>().value.IsNull());
            const bool r_null =
                (rc->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 rc->Cast<BoundConstantExpression>().value.IsNull());
            if (l_null || r_null) {
                provably_false = true;
            }
        }
        folded_preds.push_back(
            make_uniq<BoundComparisonExpression>(cond.comparison, std::move(lc), std::move(rc)));
    }
    if (join_node.join_predicate) {
        CheckNonBinaryCollationOrThrow(*join_node.join_predicate);
        unique_ptr<Expression> pc = join_node.join_predicate->Copy();
        if (!SubstituteScalarRefsInExpr(pc, scalar_map)) {
            return fallback_with_eval_scalar();
        }
        folded_preds.push_back(std::move(pc));
    }

    if (provably_false && !NodeSubtreeContainsErrorFunc(*join_node.children[probe_idx])) {
        out_table =
            MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id);
        return true;
    }

    DeviceTable probe_tbl = ExecuteExecNode(state, *join_node.children[probe_idx]);
    EnsureHostTableUploadedToGpu(state, probe_tbl);
    if (probe_tbl.row_count == 0ULL) {
        out_table =
            MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id);
        return true;
    }

    DeviceColumn pred_col =
        EvaluateConjunctionOnGpu(state, probe_tbl, folded_preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) {
        pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    }
    DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    if (probe_tbl.has_filter_bitmask) {
        fbits = IntersectBitmasksOnGpu(probe_tbl.filter_bitmask, fbits, probe_tbl.row_count,
                                       state.device_id);
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceBuffer d_sel_ids(probe_tbl.row_count * sizeof(uint32_t), state.device_id);
    uint64_t surv_n = 0ULL;
    CheckPrimStatus(papi.select_nonzero(nullptr, fbits.As<uint64_t>(), probe_tbl.row_count,
                                       d_sel_ids.As<uint32_t>(), &surv_n, state.device_id),
                   "TryExecuteScalarSubqueryJoinRhs:select_nonzero");
    state.RecordKernelLaunch(1ULL);

    if (surv_n == 0ULL) {
        out_table =
            MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id);
        return true;
    }

    const vector<idx_t> &probe_pmap =
        (probe_idx == 0u) ? join_node.left_projection_map : join_node.right_projection_map;
    const vector<idx_t> &scalar_pmap =
        (scalar_idx == 0u) ? join_node.left_projection_map : join_node.right_projection_map;

    auto append_gathered_probe = [&](DeviceTable &dst) {
        if (probe_pmap.empty()) {
            for (size_t c = 0u; c < probe_tbl.columns.size(); ++c) {
                dst.columns.push_back(GatherColumn(
                    probe_tbl.columns[c], d_sel_ids.As<int32_t>(), surv_n, false, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < probe_pmap.size(); ++i) {
                dst.columns.push_back(GatherColumn(
                    probe_tbl.columns[probe_pmap[i]], d_sel_ids.As<int32_t>(), surv_n, false,
                    state.device_id));
            }
        }
    };

    DeviceTable res;
    res.row_count = surv_n;
    res.device_id = state.device_id;
    res.bindings = join_node.output_bindings;
    if (is_semi_probe) {
        append_gathered_probe(res);
    } else if (scalar_idx == 1u) {
        append_gathered_probe(res);
        AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, scalar_pmap, surv_n,
                                           state.device_id, res);
    } else {
        AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, scalar_pmap, surv_n,
                                           state.device_id, res);
        append_gathered_probe(res);
    }
    out_table = std::move(res);
    return true;
}

bool TryPrepareTwoStageGpuAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                   DeviceTable &input_out) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || !agg_node.is_two_stage_gpu_agg ||
        agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }

    std::vector<const ExecNode *> mid_projs;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && mid_projs.size() < 6u &&
           cur->children.size() == 1u && cur->children[0]) {
        mid_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE) {
        return false;
    }

    DeviceTable stage = ExecuteExecNode(state, *cur);
    EnsureHostTableUploadedToGpu(state, stage);
    EnsureCompactedOnGpu(stage, state.device_id);

    for (size_t p = mid_projs.size(); p > 0u; --p) {
        stage = ApplyGpuProjectionOnVram(state, *mid_projs[p - 1u], stage);
    }

    input_out = std::move(stage);
    return true;
}

} // namespace tenzza
} // namespace duckdb
