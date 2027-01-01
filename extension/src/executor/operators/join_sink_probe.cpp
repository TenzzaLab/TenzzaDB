// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Observation identity changes: MITNAR-1.0, TenzzaLab 2026.
// Original code: Apache-2.0. Relational key and representative changes: MITNAR-1.0, TenzzaLab 2026.
// 3-Facet GPU Join Sink & Probe Operator (`JoinSinkProbeOperator`, `GpuHashBuildSink`,
// `DelimDistinctSink`, `GpuJoinProbeOp`) with Single `switch (join_dispatch)` and `IAqeAdaptable`.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO static estimates (SC-19b); ZERO Try* defs (SC-19a).

#include "executor/operators/join_sink_probe.hpp"

#include "abi/nested_column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dict_propagation.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_residual_rewrite.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_relational_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/column_type.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);

namespace {

static const uint32_t kDefaultDelimBufferId = 0x70000001u;
static const uint64_t kMaxDelimCountWalkDepth = 64u;
uint8_t FlipRangeOp(uint8_t cmp_op) {
    switch (cmp_op) {
    case TENZZA_JOIN_CMP_LT: return static_cast<uint8_t>(TENZZA_JOIN_CMP_GT);
    case TENZZA_JOIN_CMP_LE: return static_cast<uint8_t>(TENZZA_JOIN_CMP_GE);
    case TENZZA_JOIN_CMP_GT: return static_cast<uint8_t>(TENZZA_JOIN_CMP_LT);
    case TENZZA_JOIN_CMP_GE: return static_cast<uint8_t>(TENZZA_JOIN_CMP_LE);
    default: return cmp_op;
    }
}
uint64_t EstimateTableApproxBytes(const DeviceTable &t) {
    const uint64_t rows = EffectiveObservedRows(t), bpr = static_cast<uint64_t>(EstimateObservedRowBytes(t));
    if (!rows) return 0ULL;
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    return (rows > max_v / bpr) ? max_v : (rows * bpr);
}
bool ProjectJoinInputs(const DeviceTable &source, const std::unordered_set<uint64_t> &used, DeviceTable &out) {
    out.row_count = source.row_count; out.device_id = source.device_id;
    for (size_t i = 0u; i < source.bindings.size(); ++i) {
        if (!used.count(PackBindingKey(source.bindings[i]))) continue;
        if (i >= source.columns.size()) return false;
        out.bindings.push_back(source.bindings[i]); out.columns.push_back(ShareColumn(source.columns[i]));
    }
    return true;
}
bool LowerWideJoinComparison(const Expression &predicate, const DeviceTable &build, const DeviceTable &probe, TenzzaExprProgramDesc &program) {
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    const LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.uses_int128 || !lowered.string_ops.empty() || lowered.program.output_dtype != TENZZA_DTYPE_BOOL ||
        lowered.program.collation_is_non_binary || lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS ||
        lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS || build.columns.size() + probe.columns.size() > 32u) return false;
    program = lowered.program; program.num_inputs = static_cast<uint8_t>(build.columns.size() + probe.columns.size());
    for (uint16_t pc = 0u; pc < program.num_instructions; ++pc) {
        TenzzaExprInstr &ins = program.instructions[pc];
        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: {
            if (ins.src0_reg >= lowered.inputs.size() || lowered.inputs[ins.src0_reg].is_bound_ref) return false;
            idx_t index = 0u;
            if (build.FindColumnByBinding(lowered.inputs[ins.src0_reg].binding, index)) ins.src0_reg = static_cast<uint8_t>(index);
            else if (probe.FindColumnByBinding(lowered.inputs[ins.src0_reg].binding, index)) ins.src0_reg = static_cast<uint8_t>(build.columns.size() + index);
            else return false;
            break;
        }
        case TENZZA_EOP_REFERENCE: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM: case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_OR: case TENZZA_EOP_AND: case TENZZA_EOP_NOT: break;
        default: return false;
        }
    }
    return true;
}
bool FoldScalarNonEquiToResidual(const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                 const DeviceTable &build_src, const DeviceTable &probe_src,
                                 const Expression *existing_inline_pred, DeviceTable &pred_build_out,
                                 DeviceTable &pred_probe_out, TenzzaExprProgramDesc &prog_out) {
    std::unordered_set<uint64_t> lhs_set, rhs_set, used;
    for (const auto &b : lhs.bindings) lhs_set.insert(PackBindingKey(b));
    for (const auto &b : rhs.bindings) rhs_set.insert(PackBindingKey(b));
    uint32_t equi_cnt = 0u; vector<unique_ptr<Expression>> terms;
    for (const auto &cond : node.join_conditions) {
        TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ; bool is_ndf = false;
        if (!cond.left || !cond.right || !TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf)) return false;
        if (rop == TENZZA_JOIN_CMP_EQ) { ++equi_cnt; continue; }
        const LogicalType &lt = cond.left->return_type, &rt = cond.right->return_type;
        if (cond.left->IsVolatile() || cond.right->IsVolatile() || cond.left->HasSubquery() || cond.right->HasSubquery() ||
            !ResolveColumnType(lt).InlineFixed64() || !ResolveColumnType(rt).InlineFixed64() || lt.id() != rt.id() ||
            (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(lt) != DecimalType::GetScale(rt))) return false;
        std::unordered_set<uint64_t> lb, rb;
        if (!CollectJoinColRefBindings(*cond.left, lb) || !CollectJoinColRefBindings(*cond.right, rb) || (lb.empty() && rb.empty())) return false;
        for (uint64_t k : lb) { if (!lhs_set.count(k) || rhs_set.count(k)) return false; used.insert(k); }
        for (uint64_t k : rb) { if (!rhs_set.count(k) || lhs_set.count(k)) return false; used.insert(k); }
        terms.push_back(make_uniq<BoundComparisonExpression>(cond.comparison, cond.left->Copy(), cond.right->Copy()));
    }
    if (equi_cnt == 0u || terms.empty()) return false;
    if (existing_inline_pred != nullptr) {
        if (!CollectJoinColRefBindings(*existing_inline_pred, used)) return false;
        for (uint64_t k : used) if (lhs_set.count(k) && rhs_set.count(k)) return false;
        terms.push_back(existing_inline_pred->Copy());
    }
    unique_ptr<Expression> combined = (terms.size() == 1u) ? std::move(terms[0]) : unique_ptr<Expression>();
    if (!combined) { auto c = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND); c->children = std::move(terms); combined = std::move(c); }
    DeviceTable cand_build, cand_probe; TenzzaExprProgramDesc cand_prog{};
    if (!ProjectJoinInputs(build_src, used, cand_build) || !ProjectJoinInputs(probe_src, used, cand_probe) ||
        uint64_t(cand_build.columns.size()) + cand_probe.columns.size() + 2ULL * equi_cnt > UINT8_MAX ||
        !LowerJoinResidualProgram(*combined, cand_build, cand_probe, cand_prog)) return false;
    for (uint16_t pc = 0u; pc < cand_prog.num_instructions; ++pc) {
        const uint8_t op = cand_prog.instructions[pc].opcode;
        if (cand_prog.instructions[pc].result_type == TENZZA_DTYPE_I128 || op == TENZZA_EOP_DECIMAL_DIV ||
            op == TENZZA_EOP_DECIMAL128_ADD || op == TENZZA_EOP_DECIMAL128_SUB ||
            op == TENZZA_EOP_DECIMAL128_MUL || op == TENZZA_EOP_DECIMAL128_DIV) return false;
    }
    pred_build_out = std::move(cand_build); pred_probe_out = std::move(cand_probe); prog_out = cand_prog;
    return true;
}
bool ApplyJoinAqeReplanToDecision(const PhysicalNodePlan &phys_plan, const AqeReplanOutcome &outcome, JoinAqeBreakerDecision &decision) {
    if (outcome.authorization_rejected || !outcome.decision.replan_required) return false;
    const AqeFallbackPolicy &policy = phys_plan.aqe_fallback;
    decision.aqe_replan_applied = true;
    if (outcome.join_strategy_changed && IsJoinStrategyAuthorizedByPolicy(policy, outcome.target_join_strategy)) {
        decision.effective_strategy = outcome.target_join_strategy;
        if (outcome.target_join_strategy == JoinStrategy::HashJoinPartitioned) decision.selected_variant_hint = TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    }
    if (outcome.toggle_runtime_sip && (!phys_plan.cost_selected || policy.allow_runtime_sip)) decision.use_sip_bloom = outcome.target_use_sip_bloom;
    return true;
}
uint32_t CountDelimGetConsumersRecursive(const ExecNode &node, uint32_t depth) {
    if (depth > kMaxDelimCountWalkDepth) return 0u;
    if (node.kind == ExecNodeKind::DELIM_GET) return 1u;
    if (node.kind == ExecNodeKind::DELIM_JOIN) {
        const size_t prod_idx = node.delim_flipped ? 1u : 0u;
        return (prod_idx < node.children.size() && node.children[prod_idx])
                   ? CountDelimGetConsumersRecursive(*node.children[prod_idx], depth + 1u) : 0u;
    }
    uint32_t total = 0u;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) total += CountDelimGetConsumersRecursive(*node.children[c], depth + 1u);
    }
    return total;
}
class ScopedDelimStackEntryGuard {
public:
    ScopedDelimStackEntryGuard(std::vector<const DeviceTable *> &st, const DeviceTable *tbl) : stack_(st) { stack_.push_back(tbl); }
    ~ScopedDelimStackEntryGuard() { if (!stack_.empty()) stack_.pop_back(); }
    ScopedDelimStackEntryGuard(const ScopedDelimStackEntryGuard &) = delete;
    ScopedDelimStackEntryGuard &operator=(const ScopedDelimStackEntryGuard &) = delete;
private:
    std::vector<const DeviceTable *> &stack_;
};
bool BuildEquiSipBloomOnTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &build_table, int fixed_side_or_neg1,
                              ScopedSipBloomFilter &bloom_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin() || api.join_bloom_build == nullptr || build_table.row_count == 0ULL ||
        node.join_conditions.empty() || node.join_conditions.size() > TENZZA_JOIN_MAX_KEYS) { return false; }
    std::vector<DeviceColumn> bkeys; std::vector<TenzzaColumnView> bviews; std::vector<TenzzaJoinKeySpec> bspecs;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) return false;
        if (cond.comparison != ExpressionType::COMPARE_EQUAL && cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) continue;
        if (cond.left->return_type != cond.right->return_type || cond.left->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            cond.right->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
        const Expression *bexpr = nullptr;
        if (fixed_side_or_neg1 >= 0) bexpr = (fixed_side_or_neg1 == 0) ? cond.left.get() : cond.right.get();
        else {
            idx_t bcol_idx = 0u;
            if (build_table.FindColumnByBinding(cond.right->Cast<BoundColumnRefExpression>().binding, bcol_idx)) bexpr = cond.right.get();
            else if (build_table.FindColumnByBinding(cond.left->Cast<BoundColumnRefExpression>().binding, bcol_idx)) bexpr = cond.left.get();
            else return false;
        }
        DeviceColumn bk = EvaluateExprOnGpu(state, build_table, *bexpr, ExprLoweringSite::JOIN_RESIDUAL);
        if (bk.logical_type.id() == LogicalTypeId::INTERVAL) bk = MakeTemporalComparisonKey(state, bk);
        if (JoinNeedsFlatKey(bk, state.device_id, false)) EnsureFlatOnGpu(bk, state.device_id);
        TenzzaJoinKeySpec ks{}; ks.build_col_idx = static_cast<uint32_t>(bviews.size()); ks.probe_col_idx = ks.build_col_idx;
        ks.is_not_distinct_from = (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ); bspecs.push_back(ks); bviews.push_back(bk.MakeViewAllowIndexed()); bkeys.push_back(std::move(bk));
    }
    if (bspecs.empty()) return false;
    TenzzaTableDesc bdesc{}; bdesc.num_cols = static_cast<uint32_t>(bviews.size()); bdesc.row_count = build_table.row_count; bdesc.cols = &bviews[0];
    if (api.join_bloom_build(&bdesc, &bspecs[0], static_cast<uint32_t>(bspecs.size()), &bloom_out.handle, device_id) != TENZZA_JOIN_OK) return false;
    bloom_out.active = true; state.RecordKernelLaunch(1ULL); return true;
}
bool IsJoinRootNodeKind(ExecNodeKind k) {
    return k == ExecNodeKind::COMPARISON_JOIN || k == ExecNodeKind::ANY_JOIN || k == ExecNodeKind::CROSS_PRODUCT || k == ExecNodeKind::DELIM_JOIN || k == ExecNodeKind::ASOF_JOIN;
}
bool UnwindOuterProjsToJoin(const ExecNode &root, std::vector<const ExecNode *> &outer_projs_out, const ExecNode *&target_out) {
    outer_projs_out.clear(); target_out = nullptr; const ExecNode *cur = &root;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u && cur->children[0] && outer_projs_out.size() < 8u) { outer_projs_out.push_back(cur); cur = cur->children[0].get(); }
    if (!cur || !IsJoinRootNodeKind(cur->kind)) return false;
    target_out = cur; return true;
}
JoinStrategy VariantHintToJoinStrategy(int32_t vh, JoinStrategy fallback) {
    switch (vh) {
    case TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED: return JoinStrategy::HashJoinPartitioned;
    case TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM: return JoinStrategy::HashJoinSipPushdown;
    case TENZZA_JOIN_VARIANT_J5_RANGE_NLJ: case TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE: return JoinStrategy::NestedLoopOrRangeJoin;
    case TENZZA_JOIN_VARIANT_J8_ASOF: return JoinStrategy::AsofJoin;
    case TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST: case TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE: case TENZZA_JOIN_VARIANT_J6_SKEW_COOP: return JoinStrategy::HashJoinMaterialized;
    default: return fallback;
    }
}
} // namespace

// GpuHashBuildSink (GpuSink + IAqeAdaptable)
GpuHashBuildSink::GpuHashBuildSink(ExecRuntimeState &state, const ExecNode &join_node, const PhysicalNodePlan &phys_plan, DeviceId device_id,
                                   TenzzaStream stream, AqeRuntimeDriver *aqe_driver_opt, IRuntimeStatsSink *stats_sink_opt, uint64_t vram_budget_bytes)
    : state_(state), join_node_(join_node), phys_plan_(phys_plan), device_id_(device_id), stream_(stream), aqe_driver_opt_(aqe_driver_opt),
      stats_sink_opt_(stats_sink_opt), vram_budget_bytes_(vram_budget_bytes), observed_probe_rows_(0ULL), approx_build_bytes_(0ULL),
      probe_row_bytes_(16u), morsels_consumed_(0u), last_stream_slot_(0u), publish_buffer_id_(0u), publish_ref_count_(0u), both_sides_materialized_(false) {}
GpuHashBuildSink::~GpuHashBuildSink() {}
void GpuHashBuildSink::CheckVramBudgetOrThrow() {
    if (vram_budget_bytes_ > 0ULL && approx_build_bytes_ > vram_budget_bytes_) {
        const uint64_t req = approx_build_bytes_; build_tables_.clear(); approx_build_bytes_ = 0ULL;
        throw GpuVramBudgetExceeded(req, vram_budget_bytes_, "GpuHashBuildSink build state exceeds VRAM budget");
    }
}
bool GpuHashBuildSink::ApplyAqeReplan(const AqeReplanOutcome &outcome) { return ApplyJoinAqeReplanToDecision(phys_plan_, outcome, decision_); }
void GpuHashBuildSink::ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    if (!morsel.row_count && !build_tables_.empty()) return;
    ConsumeTable(device_id, stream, stream_slot, ConvertMorselToDeviceTable(std::move(morsel), device_id, nullptr));
}
void GpuHashBuildSink::ConsumeTable(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, DeviceTable &&table) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    if (!table.row_count && !build_tables_.empty()) return;
    approx_build_bytes_ += EstimateTableApproxBytes(table); ++morsels_consumed_; build_tables_.push_back(std::move(table)); CheckVramBudgetOrThrow();
}
bool RunStageHashBuildOnSink(ExecRuntimeState &state, const ExecNode &join_node, const PhysicalNodePlan &phys_plan,
                             const DeviceTable &bt, uint64_t &unique_keys_out) {
    if (IsJoinTier1Base(state, &phys_plan) || !state.forced_variant.empty() || !HasStageExecHashBuild() ||
        !bt.row_count || bt.row_count > 262144ULL || join_node.join_conditions.empty() || join_node.join_conditions.size() > 8u) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && bt.row_count * 64ULL > hr / 4ULL) return false;
    const bool has_fmask = bt.has_filter_bitmask && !bt.filter_bitmask.Empty();
    std::vector<TenzzaColumnView> iv; std::vector<size_t> s2v(bt.columns.size(), bt.columns.size());
    auto bind_col = [&](size_t slot, uint32_t &vo) -> bool {
        if (slot >= bt.columns.size()) return false;
        const DeviceColumn &c = bt.columns[slot];
        if (c.host_source || c.IsNativeNested() || c.dtype == TENZZA_DTYPE_VARCHAR ||
            !(c.IsFlat() || c.IsTransientCompressedFixed())) return false;
        if (s2v[slot] == bt.columns.size()) { if (iv.size() >= 32u) return false; s2v[slot] = iv.size(); iv.push_back(c.ToColumnView()); }
        vo = static_cast<uint32_t>(s2v[slot]); return true;
    };
    auto in_bt = [&](const Expression &e) -> bool {
        std::unordered_set<uint64_t> bs; if (!CollectJoinColRefBindings(e, bs) || bs.empty()) return false;
        for (auto it = bs.begin(); it != bs.end(); ++it) {
            bool ok = false; for (size_t c = 0u; c < bt.bindings.size() && !ok; ++c) ok = (PackBindingKey(bt.bindings[c]) == *it);
            if (!ok) return false;
        }
        return true;
    };
    std::vector<uint32_t> kcols; std::vector<TenzzaExprProgramDesc> kprogs; std::vector<uint8_t> is_ke; bool any_ke = false;
    for (size_t k = 0u; k < join_node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (!cond.left || !cond.right || cond.comparison != ExpressionType::COMPARE_EQUAL) continue;
        const Expression *be = in_bt(*cond.right) ? cond.right.get() : (in_bt(*cond.left) ? cond.left.get() : nullptr);
        if (!be) return false;
        if (be->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            idx_t slot = 0u; uint32_t vi = 0u;
            if (!bt.FindColumnByBinding(be->Cast<BoundColumnRefExpression>().binding, slot) || !bind_col(slot, vi)) return false;
            kcols.push_back(vi); kprogs.push_back(TenzzaExprProgramDesc()); is_ke.push_back(0u);
        } else {
            ExprLoweringOptions lo; lo.site = ExprLoweringSite::JOIN_RESIDUAL;
            LoweredExprProgram low = ExprProgramLowerer::LowerExpression(*be, lo);
            if (!low.ok || !low.string_ops.empty() || low.program.collation_is_non_binary || low.program.output_dtype == TENZZA_DTYPE_VARCHAR) return false;
            for (uint16_t pc = 0u; pc < low.program.num_instructions; ++pc) {
                TenzzaExprInstr &ins = low.program.instructions[pc]; if (ins.opcode != TENZZA_EOP_COLUMN) continue;
                if (ins.src0_reg >= low.inputs.size()) return false;
                idx_t slot = low.inputs[ins.src0_reg].is_bound_ref ? low.inputs[ins.src0_reg].ref_index : 0u; uint32_t vi = 0u;
                if ((!low.inputs[ins.src0_reg].is_bound_ref && !bt.FindColumnByBinding(low.inputs[ins.src0_reg].binding, slot)) || !bind_col(slot, vi)) return false;
                ins.src0_reg = static_cast<uint8_t>(vi);
            }
            low.program.num_inputs = static_cast<uint8_t>(iv.size()); kcols.push_back(0u); kprogs.push_back(low.program); is_ke.push_back(1u); any_ke = true;
        }
    }
    if (kcols.empty() || (!has_fmask && !any_ke)) return false;
    std::vector<const TenzzaExprProgramDesc *> kp(kcols.size(), nullptr);
    for (size_t k = 0u; k < kcols.size(); ++k) if (is_ke[k]) kp[k] = &kprogs[k];
    TenzzaStageHashBuildDesc desc; std::memset(&desc, 0, sizeof(desc));
    desc.struct_size = static_cast<uint32_t>(sizeof(desc)); desc.flags = TENZZA_STAGE_HASH_BUILD_FLAG_DEDUP_KEYS;
    desc.row_count = bt.row_count; desc.num_input_cols = static_cast<uint32_t>(iv.size()); desc.num_key_cols = static_cast<uint32_t>(kcols.size());
    desc.input_cols = &iv[0]; desc.d_in_filter_bits_or_null = has_fmask ? bt.filter_bitmask.As<uint64_t>() : nullptr;
    desc.key_col_indices = &kcols[0]; desc.key_exprs_or_null = any_ke ? &kp[0] : nullptr; desc.device_id = state.device_id;
    TenzzaStageHashBuildResult res; std::memset(&res, 0, sizeof(res));
    if (DispatchStageHashBuild(desc, res) != TENZZA_EXPR_OK) return false;
    unique_keys_out = res.unique_keys_out; state.RecordKernelLaunch(1ULL); return true;
}

void GpuHashBuildSink::EvaluateBreakerAqeAndFeedback(const DeviceTable &build_table) {
    JoinSinkProbeOperator op(state_, join_node_, &phys_plan_);
    decision_ = op.SelectNextMode(build_table, observed_probe_rows_, probe_row_bytes_, both_sides_materialized_, aqe_driver_opt_, stats_sink_opt_, nullptr);
    uint64_t stage_unique_keys = 0ULL;
    if (RunStageHashBuildOnSink(state_, join_node_, phys_plan_, build_table, stage_unique_keys))
        decision_.measured_build_ndv = stage_unique_keys;
    if (!both_sides_materialized_ && decision_.use_sip_bloom && !sip_bloom_.active && decision_.actual_build_rows > 0ULL &&
        BuildEquiSipBloomOnTable(state_, join_node_, build_table, -1, sip_bloom_, static_cast<int32_t>(device_id_)) && decision_.aqe_sip_activated)
        EmitJoinAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "runtime_sip_activate", "HashJoinMaterialized", "HashJoinSipPushdown", decision_.actual_build_rows, "build_side_measured_sink_sip_bloom");
}
DeviceTable GpuHashBuildSink::FinalizeBuildTable(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry *registry_opt, PipelineStreamContext *stream_ctx_opt) {
    device_id_ = device_id; stream_ = stream; DeviceTable out;
    if (build_tables_.empty()) { out.device_id = static_cast<int32_t>(device_id); out.row_count = 0ULL; }
    else if (build_tables_.size() == 1u) { out = std::move(build_tables_[0]); }
    else {
        vector<LogicalType> types; types.reserve(build_tables_[0].columns.size());
        for (size_t c = 0u; c < build_tables_[0].columns.size(); ++c) types.push_back(build_tables_[0].columns[c].logical_type);
        out = ConcatDeviceTablesOnGpu(state_, build_tables_, types, build_tables_[0].bindings);
    }
    build_tables_.clear(); EvaluateBreakerAqeAndFeedback(out);
    if (registry_opt && publish_ref_count_ > 0u) {
        DeviceTable shared_copy = ShareTable(out); std::vector<StreamScopedDeviceBuf> empty_bufs;
        registry_opt->Publish(publish_buffer_id_, std::move(shared_copy), std::move(empty_bufs), publish_ref_count_, device_id_, last_stream_slot_, decision_.actual_build_bytes, stream_ctx_opt);
    }
    return out;
}
void GpuHashBuildSink::Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) { (void)FinalizeBuildTable(device_id, stream, &registry, nullptr); }

// DelimDistinctSink
DelimDistinctSink::DelimDistinctSink(ExecRuntimeState &state, const ExecNode &delim_node, DeviceId device_id, TenzzaStream stream, PipelineStreamContext *stream_ctx_opt)
    : state_(state), delim_node_(delim_node), device_id_(device_id), stream_(stream), stream_ctx_opt_(stream_ctx_opt),
      publish_buffer_id_(kDefaultDelimBufferId), publish_ref_count_(1u), last_stream_slot_(0u), distinct_rows_(0ULL), has_producer_(false) {}
DelimDistinctSink::~DelimDistinctSink() {}
void DelimDistinctSink::ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot;
    DeviceTable tbl = ConvertMorselToDeviceTable(std::move(morsel), device_id, nullptr);
    if (!has_producer_) { producer_table_ = std::move(tbl); has_producer_ = true; }
    else if (tbl.row_count > 0ULL) {
        std::vector<DeviceTable> parts; parts.push_back(std::move(producer_table_)); parts.push_back(std::move(tbl)); vector<LogicalType> types;
        for (size_t c = 0u; c < parts[0].columns.size(); ++c) types.push_back(parts[0].columns[c].logical_type);
        producer_table_ = ConcatDeviceTablesOnGpu(state_, parts, types, parts[0].bindings);
    }
}
void DelimDistinctSink::ConsumeProducerTable(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, const DeviceTable &producer_table) {
    device_id_ = device_id; stream_ = stream; last_stream_slot_ = stream_slot; producer_table_ = ShareTable(producer_table); has_producer_ = true;
}
void DelimDistinctSink::Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) {
    device_id_ = device_id; stream_ = stream; DeviceTable raw_delim;
    raw_delim.row_count = producer_table_.row_count; raw_delim.device_id = static_cast<int32_t>(device_id); std::vector<idx_t> all_delim_cols;
    const size_t nd = delim_node_.duplicate_eliminated_columns.size();
    raw_delim.columns.reserve(nd); raw_delim.bindings.reserve(nd); all_delim_cols.reserve(nd);
    for (size_t i = 0u; i < nd; ++i) {
        CheckNonBinaryCollationOrThrow(*delim_node_.duplicate_eliminated_columns[i]);
        raw_delim.columns.push_back(EvaluateExprOnGpu(state_, producer_table_, *delim_node_.duplicate_eliminated_columns[i], ExprLoweringSite::GROUP_BY_KEY));
        raw_delim.bindings.push_back(ColumnBinding(0, i)); all_delim_cols.push_back(static_cast<idx_t>(i));
    }
    if (producer_table_.has_filter_bitmask) ShareFilterBitmaskMeta(producer_table_, raw_delim);
    DeviceTable dedup_delim = DeduplicateTableOnGpu(state_, raw_delim, all_delim_cols); distinct_rows_ = dedup_delim.row_count;
    const uint64_t approx_bytes = EstimateTableApproxBytes(dedup_delim); std::vector<StreamScopedDeviceBuf> empty_bufs;
    registry.Publish(publish_buffer_id_, std::move(dedup_delim), std::move(empty_bufs), std::max<uint32_t>(1u, publish_ref_count_), device_id_, last_stream_slot_, approx_bytes, stream_ctx_opt_);
}
uint32_t DelimDistinctSink::CountDelimGetConsumers(const ExecNode &subtree) { return CountDelimGetConsumersRecursive(subtree, 0u); }
DeviceTable DelimDistinctSink::MaterializeDelimTableFromEntry(ExecRuntimeState &state, const ExecNode &delim_get_node, const DeviceTable &active_delim) {
    DeviceTable out = ShareTable(active_delim);
    if (out.columns.size() != delim_get_node.output_bindings.size()) throw InternalException("[OWNER:EXECUTOR_EXEC] DELIM_GET column count mismatch with active delim table");
    for (size_t c = 0u; c < out.columns.size() && c < delim_get_node.output_types.size(); ++c)
        if (out.columns[c].logical_type != delim_get_node.output_types[c]) out.columns[c] = CastColumnOnGpu(state, out.columns[c], delim_get_node.output_types[c]);
    out.bindings = delim_get_node.output_bindings; return out;
}

JoinSinkProbeOperator::JoinSinkProbeOperator(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan *plan_opt)
    : state_(state), node_(node), phys_plan_(plan_opt ? *plan_opt : node.phys_plan), decision_() {}
JoinOperatorDescriptor JoinSinkProbeOperator::Describe(const ExecNode &node) {
    JoinOperatorDescriptor d; d.dispatch = node.phys_plan.join_dispatch; d.strategy = node.phys_plan.join_strategy; d.aot_gate_class = node.phys_plan.aot_gate_class; d.data_feature_trust = node.phys_plan.data_feature_trust;
    d.supports_aqe = (node.kind != ExecNodeKind::ASOF_JOIN) && (node.original_type != LogicalOperatorType::LOGICAL_POSITIONAL_JOIN); return d;
}
bool JoinSinkProbeOperator::ApplyAqeReplan(const AqeReplanOutcome &outcome) { return ApplyJoinAqeReplanToDecision(phys_plan_, outcome, decision_); }
AqeBreakerObservation JoinSinkProbeOperator::ObserveRuntime(const DeviceTable &build_table, uint64_t live_headroom_bytes) const {
    const uint64_t actual_rows = EffectiveObservedRows(build_table), actual_bytes = EstimateTableApproxBytes(build_table);
    AqeBreakerObservation obs; obs.base.breaker_id = phys_plan_.pipeline_stage_id; obs.base.actual_rows = actual_rows; obs.base.actual_bytes = actual_bytes;
    obs.base.live_vram_headroom_bytes = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown) ? live_headroom_bytes : 0ULL;
    obs.live_free_vram_bytes = obs.base.live_vram_headroom_bytes; obs.actual_ndv = actual_rows; obs.is_measured_actual = true;
    // A build count describes this join; do not borrow a child identity.
    const auto &stats = node_.est_stats;
    if (stats.populated && stats.source_table_hash && stats.stage_fingerprint) { obs.table_hash = stats.source_table_hash; obs.committed_epoch = stats.source_committed_epoch; obs.stage_fingerprint = stats.stage_fingerprint; }
    obs.current_join_strategy = phys_plan_.join_strategy; obs.current_swap_join_sides = phys_plan_.swap_join_sides; obs.current_use_sip_bloom = phys_plan_.use_sip_bloom; return obs;
}
JoinAqeBreakerDecision JoinSinkProbeOperator::SelectNextMode(const DeviceTable &build_table, uint64_t measured_probe_rows,
                                                             uint32_t measured_probe_row_bytes, bool /*both_sides_materialized*/,
                                                             AqeRuntimeDriver *aqe_driver_opt, IRuntimeStatsSink *stats_sink_opt,
                                                             AqeReplanHook *replan_hook_opt) {
    const bool is_tier1 = (EffectiveJoinTier(state_, &phys_plan_) == ExecutionTier::Tier1Base);
    const AqeFallbackPolicy &policy = phys_plan_.aqe_fallback;
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state_.device_id);
    const AqeBreakerObservation obs = ObserveRuntime(build_table, QueryLiveArbitratorHeadroomBytes(state_.device_id));
    const uint64_t actual_rows = obs.base.actual_rows, actual_bytes = obs.base.actual_bytes;
    const uint32_t build_bpr = EstimateObservedRowBytes(build_table);
    decision_ = JoinAqeBreakerDecision();
    decision_.actual_build_rows = actual_rows; decision_.actual_build_bytes = actual_bytes;
    decision_.measured_build_ndv = actual_rows; decision_.effective_strategy = phys_plan_.join_strategy;
    PipelineBreaker br; br.breaker_id = phys_plan_.pipeline_stage_id; br.producer_stage_id = phys_plan_.pipeline_stage_id;
    br.kind = PipelineBreakerKind::HashJoinBuild; br.estimated_rows = actual_rows; br.estimated_bytes = actual_bytes; br.aqe_checkpoint_enabled = true;
    AqeReplanOutcome aqe_out;
    const bool cacheable = obs.table_hash && obs.stage_fingerprint;
    if (aqe_driver_opt != nullptr) {
        (void)aqe_driver_opt->EvaluateBreakerReplan(br, policy, obs, aqe_out); (void)ApplyAqeReplan(aqe_out);
        decision_.stats_feedback_recorded = cacheable && aqe_driver_opt->HasStatsFeedbackSink();
    } else if (stats_sink_opt && cacheable) {
        ObservedBreakerStats s; s.actual_rows = actual_rows; s.actual_ndv = actual_rows; s.actual_vram_bytes = actual_bytes; s.observation_count = 1ULL;
        stats_sink_opt->RecordObservedBreakerStats(BreakerStatsKey(obs.table_hash, obs.committed_epoch, obs.stage_fingerprint), s);
        decision_.stats_feedback_recorded = true;
    }
    if (replan_hook_opt != nullptr && *replan_hook_opt) {
        const AqeRuntimeDecision hdec = (*replan_hook_opt)(obs.base);
        if (hdec.replan_required) {
            decision_.aqe_replan_applied = true;
            if (hdec.swap_join_build_side && policy.allow_side_swap && node_.join_type == JoinType::INNER) aqe_out.decision.swap_join_build_side = true;
            if (hdec.switch_to_partitioned && IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinPartitioned)) {
                aqe_out.join_strategy_changed = true; aqe_out.target_join_strategy = JoinStrategy::HashJoinPartitioned;
                decision_.effective_strategy = JoinStrategy::HashJoinPartitioned;
            }
        }
    }
    decision_.swap_sides_authorized = (node_.join_type == JoinType::INNER) && (!phys_plan_.cost_selected || policy.allow_side_swap);
    if (aqe_out.decision.swap_join_build_side && !decision_.swap_sides_authorized) aqe_out.decision.swap_join_build_side = false;
    const uint32_t num_keys = std::max<uint32_t>(1u, static_cast<uint32_t>(node_.join_conditions.size()));
    TenzzaJoinKind jkind = TENZZA_JOIN_INNER; bool dummy_flip = false; (void)TryMapDuckDbJoinType(node_.join_type, jkind, dummy_flip);
    if (is_tier1) {
        const bool want_j3 = (decision_.effective_strategy == JoinStrategy::HashJoinPartitioned) ||
            (ExceedsHardwareL2JoinBuildThreshold(hw, actual_rows, num_keys) && measured_probe_rows >= std::max<uint64_t>(actual_rows / 4ULL, 65536ULL));
        const bool ok_j3 = want_j3 && IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinPartitioned);
        decision_.selected_variant_hint = ok_j3 ? TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
        decision_.effective_strategy = ok_j3 ? JoinStrategy::HashJoinPartitioned : JoinStrategy::HashJoinMaterialized;
    } else {
        int32_t cand_vh = SelectJoinVariantAtRuntimeBreaker(hw, actual_rows, build_bpr, measured_probe_rows, measured_probe_row_bytes, num_keys, true, jkind);
        if (aqe_out.join_strategy_changed && aqe_out.target_join_strategy == JoinStrategy::HashJoinPartitioned) cand_vh = TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
        const JoinStrategy cand_strat = VariantHintToJoinStrategy(cand_vh, decision_.effective_strategy);
        const bool auth = IsJoinStrategyAuthorizedByPolicy(policy, cand_strat);
        decision_.selected_variant_hint = auth ? cand_vh : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
        decision_.effective_strategy = auth ? cand_strat : JoinStrategy::HashJoinMaterialized;
    }
    if (!is_tier1 && state_.forced_variant.empty() && (!phys_plan_.cost_selected || policy.allow_runtime_sip) &&
        ShouldEnableRuntimeSipBloom(hw, actual_rows, measured_probe_rows) && !(aqe_out.toggle_runtime_sip && !aqe_out.target_use_sip_bloom)) {
        decision_.use_sip_bloom = true;
        if (!phys_plan_.use_sip_bloom) decision_.aqe_sip_activated = true;
    }
    if (!is_tier1 && state_.forced_variant.empty()) { decision_.allow_residual_extremal_rewrite = true; decision_.allow_semi_anti_dedup = (actual_rows > 0ULL); }
    return decision_;
}

DeviceTable JoinSinkProbeOperator::ExecuteOnTables(const DeviceTable &lhs_table, const DeviceTable &rhs_table, const JoinExecOptions &opts) {
    CheckQueryCancelled(state_.exec_ctx.client); ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin()) throw NotImplementedException("Native GPU hash_join_v2 symbols unavailable in libtenzza_engine.so");
    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER; bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node_.join_type, join_kind, flipped_sides)) throw NotImplementedException("Unsupported SQL JoinType in GPU executor");
    const bool is_tier1 = IsJoinTier1Base(state_, &phys_plan_); int32_t forced_join_hint = TENZZA_JOIN_VARIANT_AUTO;
    const bool has_forced_join = TryParseForcedJoinVariant(state_.forced_variant, forced_join_hint);
    if (state_.forced_variant == "join.partitioned_zeromat" ||
        (is_tier1 && IsTier2OnlyJoinForcedVariantId(state_.forced_variant))) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant);
    }
    if (!has_forced_join && opts.rewrite_depth == 0) {
        DeviceTable rewrite_out;
        if (ExecuteJoinAlgebraicRewriteWithDepth(state_, node_, lhs_table, rhs_table, opts.late_override, opts.rewrite_depth,
                                                 opts.late_mat_opt, rewrite_out)) { return rewrite_out; }
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state_.device_id); const AqeFallbackPolicy &policy = phys_plan_.aqe_fallback;
    const bool side_swap_allowed = (join_kind == TENZZA_JOIN_INNER) && (!phys_plan_.cost_selected || policy.allow_side_swap) &&
        (opts.breaker_decision_opt == nullptr || opts.breaker_decision_opt->swap_sides_authorized);
    const TenzzaJoinBloomFilterHandle *sip_bloom = opts.sip_bloom; bool inner_swapped = false;
    if (side_swap_allowed && !flipped_sides && !lhs_table.has_filter_bitmask) {
        RuntimeJoinSideForce forced_side = RuntimeJoinSideForce::AUTO;
        if (sip_bloom != nullptr) {
            forced_side = opts.sip_bloom_on_lhs ? RuntimeJoinSideForce::FORCE_LHS_BUILD : RuntimeJoinSideForce::FORCE_RHS_BUILD;
        }
        if (ShouldSwapInnerSidesAtRuntime(hw, lhs_table, rhs_table, node_.join_type, forced_side,
                                          static_cast<uint32_t>(node_.join_conditions.size())) &&
            (!has_forced_join || IsCoreJoinVariant(forced_join_hint))) {
            inner_swapped = true;
            if (!phys_plan_.swap_join_sides) {
                EmitJoinAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "join_side_swap",
                                   "HashJoinMaterialized:rhs_build", "HashJoinMaterialized:lhs_build",
                                   EffectiveObservedRows(lhs_table),
                                   "measured_inner_build_probe_swap");
            }
        }
    }
    const bool swapped = flipped_sides || inner_swapped; const DeviceTable &probe_src = swapped ? rhs_table : lhs_table;
    const DeviceTable &build_src = swapped ? lhs_table : rhs_table;
    if (build_src.has_filter_bitmask) throw InternalException("[OWNER:EXECUTOR_EXEC] ExecuteJoinOnTables received an uncompacted build filter bitmask");
    const size_t key_count = node_.join_conditions.size();
    if (key_count > UINT32_MAX || probe_src.columns.size() > UINT32_MAX - key_count || build_src.columns.size() > UINT32_MAX - key_count) {
        throw NotImplementedException("Join key or column count exceeds the descriptor index range");
    }
    const bool wide_keys = key_count > TENZZA_JOIN_MAX_KEYS;
    if (wide_keys && has_forced_join && !IsCoreJoinVariant(forced_join_hint)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant);
    }
    DeviceTable pred_probe, pred_build;
    TenzzaExprProgramDesc residual_prog{};
    bool has_inline_residual = false, post_filter_residual = false, needs_wide_registers = false;
    if (node_.join_predicate) {
        const Expression &pred = *node_.join_predicate; CheckNonBinaryCollationOrThrow(pred); std::unordered_set<uint64_t> used;
        if (CollectJoinColRefBindings(pred, used) && ProjectJoinInputs(build_src, used, pred_build) &&
            ProjectJoinInputs(probe_src, used, pred_probe)) {
            has_inline_residual = LowerJoinResidualProgram(pred, pred_build, pred_probe, residual_prog);
            if (!has_inline_residual && (!has_forced_join || !IsCoreJoinVariant(forced_join_hint))) {
                needs_wide_registers = LowerWideJoinComparison(pred, pred_build, pred_probe, residual_prog);
                has_inline_residual = needs_wide_registers;
            }
        }
        if (!has_inline_residual) post_filter_residual = true;
    }
    bool has_non_equi_cond = false;
    for (size_t k = 0u; !has_non_equi_cond && k < key_count; ++k) {
        const ExpressionType cmp = node_.join_conditions[k].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL && cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) has_non_equi_cond = true;
    }
    bool folded_non_equi = false;
    if (has_non_equi_cond && !wide_keys && join_kind != TENZZA_JOIN_MARK && !needs_wide_registers &&
        (!has_forced_join || IsCoreJoinVariant(forced_join_hint))) {
        folded_non_equi = FoldScalarNonEquiToResidual(
            node_, lhs_table, rhs_table, build_src, probe_src,
            (node_.join_predicate && has_inline_residual) ? node_.join_predicate.get() : nullptr,
            pred_build, pred_probe, residual_prog);
        if (folded_non_equi) has_inline_residual = true;
    }
    const bool post_filter_non_inner = post_filter_residual && (join_kind != TENZZA_JOIN_INNER);
    const TenzzaJoinKind exec_join_kind = post_filter_non_inner ? TENZZA_JOIN_INNER : join_kind;
    const size_t base_build_cols = has_inline_residual ? pred_build.columns.size() : 0u;
    const size_t base_probe_cols = has_inline_residual ? pred_probe.columns.size() : 0u;
    ScopedStoreRefPinGuard join_pin_l(lhs_table, nullptr), join_pin_r(rhs_table, nullptr);
    const bool ind_probe = (join_kind == TENZZA_JOIN_INNER) || (!flipped_sides && (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI));
    if ((has_inline_residual || post_filter_residual || has_non_equi_cond) && ind_probe && !opts.late_override && !opts.late_mat_opt &&
        !probe_src.has_filter_bitmask && probe_src.row_count > 16777216ULL && !wide_keys) {
        bool any_pv = false;
        for (size_t c = 0u; !any_pv && c < (has_inline_residual ? base_probe_cols : probe_src.columns.size()); ++c)
            if ((has_inline_residual ? pred_probe : probe_src).columns[c].dtype == TENZZA_DTYPE_VARCHAR) any_pv = true;
        const AqeJoinProbeChunkDecision cdec = SelectAqeJoinProbeChunkRows(
            probe_src.row_count, base_probe_cols, key_count, any_pv,
            QueryLiveArbitratorHeadroomBytes(state_.device_id), phys_plan_.pipeline_stage_id, state_.profiler);
        if (cdec.should_chunk && cdec.chunk_rows > 0ULL) {
            pred_probe = DeviceTable(); pred_build = DeviceTable(); JoinExecOptions copts = opts; copts.sip_bloom = nullptr;
            std::vector<DeviceTable> parts;
            for (uint64_t pos = 0ULL; pos < probe_src.row_count; pos += cdec.chunk_rows) {
                CheckQueryCancelled(state_.exec_ctx.client);
                DeviceTable ps = SliceTable(probe_src, pos, std::min<uint64_t>(cdec.chunk_rows, probe_src.row_count - pos), state_.device_id);
                DeviceTable co = ExecuteOnTables(swapped ? ShareTable(lhs_table) : std::move(ps), swapped ? std::move(ps) : ShareTable(rhs_table), copts);
                if (co.row_count) parts.push_back(std::move(co));
            }
            return ConcatDeviceTablesOnGpu(state_, parts, node_.output_types, node_.output_bindings);
        }
    }
    std::vector<DeviceColumn> extra_probe_keys, extra_build_keys; std::vector<TenzzaColumnView> probe_views, build_views;
    probe_views.reserve(base_probe_cols + key_count); build_views.reserve(base_build_cols + key_count);
    for (size_t c = 0u; c < base_probe_cols; ++c) {
        if (pred_probe.columns[c].IsStoreRef()) EnsureFlatOnGpu(pred_probe.columns[c], state_.device_id);
        probe_views.push_back(pred_probe.columns[c].MakeView());
    }
    for (size_t c = 0u; c < base_build_cols; ++c) {
        if (pred_build.columns[c].IsStoreRef()) EnsureFlatOnGpu(pred_build.columns[c], state_.device_id);
        build_views.push_back(pred_build.columns[c].MakeView());
    }
    std::vector<TenzzaJoinKeySpec> key_specs;
    key_specs.reserve(key_count); extra_probe_keys.reserve(key_count); extra_build_keys.reserve(key_count);
    uint32_t num_equi = 0u, num_non_equi = 0u, ndf_mask = 0u; bool ordinary_equality = true;
    for (size_t k = 0u; k < key_count; ++k) {
        const ExecJoinCondSpec &cond = node_.join_conditions[k]; CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right); TenzzaJoinRangeOp range_op = TENZZA_JOIN_CMP_EQ; bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, range_op, is_ndf)) {
            throw NotImplementedException("Unsupported join comparison operator");
        }
        if (folded_non_equi && range_op != TENZZA_JOIN_CMP_EQ) continue;
        DeviceColumn l_key = EvaluateExprOnGpu(state_, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn r_key = EvaluateExprOnGpu(state_, rhs_table, *cond.right, ExprLoweringSite::JOIN_RESIDUAL);
        if (l_key.dtype != r_key.dtype) r_key = CastColumnOnGpu(state_, r_key, l_key.logical_type);
        const bool is_range = (range_op != TENZZA_JOIN_CMP_EQ && range_op != TENZZA_JOIN_CMP_NEQ);
        if (l_key.logical_type.id() == LogicalTypeId::INTERVAL || (is_range && l_key.logical_type.id() == LogicalTypeId::TIME_TZ))
            l_key = MakeTemporalComparisonKey(state_, l_key);
        if (r_key.logical_type.id() == LogicalTypeId::INTERVAL || (is_range && r_key.logical_type.id() == LogicalTypeId::TIME_TZ))
            r_key = MakeTemporalComparisonKey(state_, r_key);
        uint8_t cmp_u8 = static_cast<uint8_t>(range_op);
        if (swapped) {
            cmp_u8 = FlipRangeOp(cmp_u8); extra_build_keys.push_back(std::move(l_key)); extra_probe_keys.push_back(std::move(r_key));
        } else { extra_probe_keys.push_back(std::move(l_key)); extra_build_keys.push_back(std::move(r_key)); }
        const uint32_t p_idx = static_cast<uint32_t>(probe_views.size()), b_idx = static_cast<uint32_t>(build_views.size());
        TenzzaColumnView placeholder{};
        probe_views.push_back(placeholder); build_views.push_back(placeholder);
        TenzzaJoinKeySpec ks{};
        ks.build_col_idx = b_idx; ks.probe_col_idx = p_idx; ks.is_not_distinct_from = is_ndf ? 1u : 0u; ks.cmp_op = cmp_u8; key_specs.push_back(ks);
        if (cmp_u8 == TENZZA_JOIN_CMP_EQ) ++num_equi; else ++num_non_equi;
        if (is_ndf) ndf_mask |= JoinNullSafeBit(key_specs.size() - 1u);
        ordinary_equality &= (cmp_u8 == TENZZA_JOIN_CMP_EQ && !is_ndf);
    }
    const size_t active_key_count = key_specs.size();
    if (has_inline_residual) {
        const uint64_t count = uint64_t(base_build_cols) + base_probe_cols + 2ULL * active_key_count;
        if (count > UINT8_MAX) throw NotImplementedException("Join predicate exceeds expression addressing range");
        for (uint16_t pc = 0u; pc < residual_prog.num_instructions; ++pc) {
            TenzzaExprInstr &ins = residual_prog.instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg >= base_build_cols) ins.src0_reg = static_cast<uint8_t>(ins.src0_reg + active_key_count);
        }
        residual_prog.num_inputs = static_cast<uint8_t>(count);
    }
    if (!SupportsJoinKeyLayout(exec_join_kind, active_key_count, num_equi != 0u, has_inline_residual, ordinary_equality)) {
        throw NotImplementedException("Unsupported comparison join predicate or key descriptor count");
    }
    const uint64_t obs_build_rows = EffectiveObservedRows(build_src), obs_probe_rows = EffectiveObservedRows(probe_src);
    const uint32_t obs_build_bytes = EstimateObservedRowBytes(build_src), obs_probe_bytes = EstimateObservedRowBytes(probe_src);
    const bool has_breaker_child = (node_.children.size() >= 2u) &&
        (IsPipelineBreakerJoinChild(node_.children[0].get()) || IsPipelineBreakerJoinChild(node_.children[1].get()));
    bool use_spec = false; int32_t variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    if (has_forced_join) {
        if ((is_tier1 && IsTier2OnlyJoinVariant(forced_join_hint)) ||
            !JoinVariantSupportsKeys(forced_join_hint, num_equi > 0u, num_non_equi > 0u, active_key_count)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant);
        }
        variant_hint = forced_join_hint; use_spec = !IsCoreJoinVariant(variant_hint);
    } else {
        const bool mark_needs_spec = (exec_join_kind == TENZZA_JOIN_MARK) && (!ordinary_equality || has_inline_residual);
        use_spec = !wide_keys && (needs_wide_registers || num_equi == 0u || num_non_equi > 0u || mark_needs_spec);
        const bool semi_anti_j3_hint = (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI) &&
            (opts.breaker_decision_opt != nullptr) &&
            (opts.breaker_decision_opt->selected_variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED);
        const bool breaker_hint_valid = (opts.breaker_decision_opt != nullptr) && opts.breaker_decision_opt->aqe_replan_applied &&
            (opts.breaker_decision_opt->actual_build_rows == obs_build_rows) && exec_join_kind != TENZZA_JOIN_MARK &&
            ((exec_join_kind != TENZZA_JOIN_SEMI && exec_join_kind != TENZZA_JOIN_ANTI) || semi_anti_j3_hint);
        if (is_tier1) {
            if (!use_spec) {
                const uint64_t min_j3 = std::max<uint64_t>(obs_build_rows / 4ULL, 65536ULL);
                const bool aqe_j3 = breaker_hint_valid && (opts.breaker_decision_opt->selected_variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED);
                const bool j3_policy_ok = !phys_plan_.cost_selected || IsJoinStrategyAuthorizedByPolicy(policy, JoinStrategy::HashJoinPartitioned);
                const bool want_j3 = (exec_join_kind != TENZZA_JOIN_MARK) && j3_policy_ok &&
                    (aqe_j3 || (ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows, num_equi) && obs_probe_rows >= min_j3));
                auto is_fixed_dedup = [](int32_t dt) {
                    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) ||
                           dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
                };
                const bool dedup_keys_ok = (extra_build_keys.size() == num_equi && extra_probe_keys.size() == num_equi) &&
                    ((num_equi == 1u && extra_build_keys[0].dtype == extra_probe_keys[0].dtype &&
                      extra_build_keys[0].IsNativeNested() == extra_probe_keys[0].IsNativeNested() &&
                      (is_fixed_dedup(extra_build_keys[0].dtype) ||
                       extra_build_keys[0].dtype == TENZZA_DTYPE_VARCHAR ||
                       extra_build_keys[0].IsNativeNested())) ||
                     (num_equi == 2u && ndf_mask == 0u &&
                      extra_build_keys[0].dtype == extra_probe_keys[0].dtype &&
                      extra_build_keys[1].dtype == extra_probe_keys[1].dtype &&
                      is_fixed_dedup(extra_build_keys[0].dtype) && is_fixed_dedup(extra_build_keys[1].dtype)));
                const bool semi_dedup_auto = (exec_join_kind == TENZZA_JOIN_SEMI) && !want_j3 &&
                    obs_build_rows > 4096ULL && !has_inline_residual && num_non_equi == 0u && !wide_keys &&
                    dedup_keys_ok && (j3_policy_ok || build_src.row_count < 2000000ULL);
                variant_hint = want_j3 ? TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED
                                       : (semi_dedup_auto ? TENZZA_JOIN_VARIANT_AUTO : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
            } else { variant_hint = (num_equi == 0u) ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ : TENZZA_JOIN_VARIANT_J6_SKEW_COOP; }
        } else if (!use_spec && num_equi > 0u && !wide_keys) {
            int32_t cand_vh = SelectJoinVariantAtRuntimeBreaker(
                hw, obs_build_rows, obs_build_bytes, obs_probe_rows, obs_probe_bytes, num_equi, has_breaker_child, exec_join_kind);
            if (breaker_hint_valid && opts.breaker_decision_opt->selected_variant_hint != TENZZA_JOIN_VARIANT_AUTO) {
                cand_vh = opts.breaker_decision_opt->selected_variant_hint;
            }
            if (phys_plan_.cost_selected) {
                const JoinStrategy cs = VariantHintToJoinStrategy(cand_vh, phys_plan_.join_strategy);
                if (!IsJoinStrategyAuthorizedByPolicy(policy, cs)) cand_vh = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
            }
            variant_hint = cand_vh;
        }
        if (!use_spec && variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED && phys_plan_.join_strategy != JoinStrategy::HashJoinPartitioned &&
            !(breaker_hint_valid && opts.breaker_decision_opt->effective_strategy == JoinStrategy::HashJoinPartitioned)) {
            EmitJoinAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "join_strategy_switch",
                               "HashJoinMaterialized", "HashJoinPartitioned", obs_build_rows, "measured_build_exceeds_l2_partition_switch");
        }
    }
    bool lowered_shared_dict_u32 = false;
    const bool allow_cross_table_u32_remap =
        !use_spec && (extra_probe_keys.size() > 1u || variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED);
    for (size_t k = 0u; k < extra_probe_keys.size() && k < extra_build_keys.size(); ++k) {
        DeviceColumn u32_b, u32_p;
        if (BindSharedDictJoinKeyAsU32(state_, extra_build_keys[k], extra_probe_keys[k], key_specs[k].cmp_op, u32_b, u32_p) ||
            (allow_cross_table_u32_remap &&
             BindCrossTableDictRemapJoinKeyAsU32(state_, extra_build_keys[k], extra_probe_keys[k], key_specs[k].cmp_op, u32_b, u32_p))) {
            extra_build_keys[k] = std::move(u32_b); extra_probe_keys[k] = std::move(u32_p); lowered_shared_dict_u32 = true;
        }
    }
    bool has_transient_dict_key = false;
    auto prep_key = [&](DeviceColumn &col, TenzzaColumnView &view_slot) {
        if (col.IsNativeNested()) {
            col = EncodeNativeNestedSortKeyOnGpu(col, state_.device_id);
        } else if (col.IsTransientDict()) {
            if (use_spec) {
                col = MaterializeTransientDictToFlatOnGpu(col, state_.device_id);
            } else {
                if (!col.dict_is_canonical) col = CanonicalizeTransientDictOnGpu(col, state_.device_id);
                if (col.IsTransientDict()) has_transient_dict_key = true;
            }
        } else if (JoinNeedsFlatKey(col, state_.device_id, use_spec)) { EnsureFlatOnGpu(col, state_.device_id); }
        view_slot = col.MakeViewAllowIndexed();
    };
    for (size_t k = 0u; k < extra_probe_keys.size(); ++k) prep_key(extra_probe_keys[k], probe_views[base_probe_cols + k]);
    for (size_t k = 0u; k < extra_build_keys.size(); ++k) prep_key(extra_build_keys[k], build_views[base_build_cols + k]);
    TenzzaTableDesc build_desc{}, probe_desc{};
    build_desc.num_cols = static_cast<uint32_t>(build_views.size()); build_desc.row_count = build_src.row_count;
    build_desc.cols = build_views.empty() ? nullptr : build_views.data();
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size()); probe_desc.row_count = probe_src.row_count;
    probe_desc.cols = probe_views.empty() ? nullptr : probe_views.data();
    if (is_tier1 || lowered_shared_dict_u32) sip_bloom = nullptr;
    if (sip_bloom && (sip_bloom->device_id != state_.device_id ||
         sip_bloom->build_row_count != build_src.row_count || sip_bloom->bloom_fp_pct > 50u ||
         (opts.sip_bloom_on_lhs != swapped) || num_equi == 0u || wide_keys)) { sip_bloom = nullptr; }
    ScopedSipBloomFilter bloom; const bool sip_policy_ok = !is_tier1 && (!phys_plan_.cost_selected || policy.allow_runtime_sip);
    const bool want_spec_bloom = !is_tier1 && use_spec && num_equi > 0u && !wide_keys &&
        (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM || (variant_hint == TENZZA_JOIN_VARIANT_AUTO &&
          (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI || exec_join_kind == TENZZA_JOIN_MARK)));
    const bool want_opt_sip_bloom = sip_policy_ok && !has_forced_join && num_equi > 0u && !wide_keys &&
        variant_hint != TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST && obs_build_rows > 4096ULL &&
        ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows, num_equi) &&
        api.join_bloom_build != nullptr && ShouldEnableRuntimeSipBloom(hw, obs_build_rows, obs_probe_rows) &&
        (exec_join_kind == TENZZA_JOIN_INNER || exec_join_kind == TENZZA_JOIN_SEMI ||
         exec_join_kind == TENZZA_JOIN_ANTI);
    if ((want_spec_bloom || want_opt_sip_bloom) && !sip_bloom) {
        CheckQueryCancelled(state_.exec_ctx.client);
        const int32_t brc = api.join_bloom_build(
            &build_desc, &key_specs[0], static_cast<uint32_t>(key_specs.size()), &bloom.handle, state_.device_id);
        if (brc == TENZZA_JOIN_OK) {
            bloom.active = true; state_.RecordKernelLaunch(1ULL);
        } else if (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM) { ThrowOnJoinStatus(brc); }
    }
    const TenzzaJoinBloomFilterHandle *active_bloom = nullptr;
    if (sip_bloom != nullptr) {
        active_bloom = sip_bloom;
    } else if (bloom.active && (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM || bloom.handle.bloom_fp_pct <= 50u)) {
        active_bloom = &bloom.handle;
        if (want_opt_sip_bloom && !phys_plan_.use_sip_bloom) {
            EmitJoinAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "runtime_sip_activate",
                               "HashJoinMaterialized", "HashJoinSipPushdown", obs_build_rows, "build_side_measured_sip_bloom_enable");
        }
    }
    const bool is_mark = (exec_join_kind == TENZZA_JOIN_MARK);
    const bool is_semi_anti = (exec_join_kind == TENZZA_JOIN_SEMI || exec_join_kind == TENZZA_JOIN_ANTI);
    const bool use_probe_fmask = !use_spec && probe_src.has_filter_bitmask;
    if (probe_src.has_filter_bitmask && !use_probe_fmask) {
        throw InternalException("[OWNER:EXECUTOR_EXEC] ExecuteJoinOnTables received an unsupported probe filter bitmask");
    }
    const bool has_probe_late_ov = (opts.late_override != nullptr) && (flipped_sides
             ? (opts.late_override->orig_rhs != nullptr && opts.late_override->d_rhs_orig_ids != nullptr)
             : (opts.late_override->orig_lhs != nullptr && opts.late_override->d_lhs_orig_ids != nullptr));
    const bool use_bitmask_out = !use_spec && is_semi_anti && !has_probe_late_ov && !post_filter_residual;
    TenzzaJoinPlanDesc plan{};
    plan.join_kind = static_cast<int32_t>(exec_join_kind); plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    if (variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED && obs_build_rows > 0ULL) {
        const uint32_t min_pbits = (hw.l2_cache_bytes > (32ULL << 20)) ? 6u : 4u;
        const uint32_t j3_slot_b = 20u + static_cast<uint32_t>(key_specs.size() > 1u ? (key_specs.size() - 1u) * 8u : 0u);
        plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, obs_build_rows, j3_slot_b, min_pbits, 8u);
    }
    plan.is_not_distinct_from_mask = ndf_mask; plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.residual_expr_or_null = has_inline_residual ? &residual_prog : nullptr; plan.bloom_pushdown_or_null = active_bloom;
    if (use_probe_fmask) plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    if (use_bitmask_out) plan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
    const bool probe_only = is_semi_anti && (!use_spec || (num_equi > 0u && (variant_hint == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM ||
                                            variant_hint == TENZZA_JOIN_VARIANT_AUTO)));
    const uint64_t probe_rows = probe_src.row_count, build_rows = build_src.row_count;
    if (probe_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        build_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw NotImplementedException("Join input exceeds signed row-id capacity");
    }
    const uint64_t eff_probe_rows = EffectiveObservedRows(probe_src); uint64_t cap_pairs = use_bitmask_out ? 0ULL : eff_probe_rows;
    if (!use_bitmask_out && !is_mark && !is_semi_anti && exec_join_kind != TENZZA_JOIN_SINGLE) {
        const uint64_t base_rows = std::max(eff_probe_rows, build_rows);
        const bool is_outer = (exec_join_kind == TENZZA_JOIN_LEFT || exec_join_kind == TENZZA_JOIN_RIGHT || exec_join_kind == TENZZA_JOIN_FULL);
        const uint64_t headroom = (base_rows >= 33554432ULL) ? (is_outer ? (base_rows >> 3u) : (base_rows >> 4u)) : 16777216ULL;
        cap_pairs = std::max<uint64_t>(64ULL, std::min<uint64_t>(2ULL * base_rows, base_rows + headroom));
        if (base_rows > 0ULL && base_rows <= 65536ULL && QueryLiveArbitratorHeadroomBytes(state_.device_id) >= (64ULL << 20)) {
            const uint64_t small_cap = std::min<uint64_t>(262144ULL, eff_probe_rows * build_rows + eff_probe_rows + build_rows);
            cap_pairs = std::max<uint64_t>(cap_pairs, small_cap);
        }
    }
    DeviceBuffer d_probe_ids, d_build_ids, d_mark_vals, d_mark_valid, d_semi_bitmask;
    if (use_bitmask_out && probe_rows > 0ULL) {
        d_semi_bitmask = use_probe_fmask ? IntersectBitmasksOnGpu(probe_src.filter_bitmask, probe_src.filter_bitmask, probe_rows, state_.device_id)
                             : DeviceBuffer(BitmaskWordCount(probe_rows) * sizeof(uint64_t), state_.device_id);
    }
    TenzzaJoinResultDesc res{};
    bool all_non_equi_range = (num_non_equi > 0u);
    for (size_t k = 0u; all_non_equi_range && k < key_specs.size(); ++k) {
        const uint8_t op = key_specs[k].cmp_op;
        if (op != TENZZA_JOIN_CMP_EQ && op != TENZZA_JOIN_CMP_LT && op != TENZZA_JOIN_CMP_LE &&
            op != TENZZA_JOIN_CMP_GT && op != TENZZA_JOIN_CMP_GE) { all_non_equi_range = false; }
    }
    auto flatten_transient_dict_keys = [&]() {
        for (size_t k = 0u; k < extra_probe_keys.size(); ++k) {
            if (extra_probe_keys[k].IsTransientDict()) {
                EnsureFlatOnGpu(extra_probe_keys[k], state_.device_id); probe_views[base_probe_cols + k] = extra_probe_keys[k].MakeView();
            }
        }
        for (size_t k = 0u; k < extra_build_keys.size(); ++k) {
            if (extra_build_keys[k].IsTransientDict()) {
                EnsureFlatOnGpu(extra_build_keys[k], state_.device_id); build_views[base_build_cols + k] = extra_build_keys[k].MakeView();
            }
        }
        has_transient_dict_key = false;
    };
    const bool use_j7_range = api.HasJoinRangeSortMerge() && !wide_keys && !is_mark && !use_bitmask_out &&
        !has_inline_residual && !probe_src.has_filter_bitmask && all_non_equi_range &&
        (variant_hint == TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE ||
         (!has_forced_join && (phys_plan_.join_dispatch == JoinDispatchKind::RangeSortMerge || num_equi == 0u)));
    bool j7_ran = false;
    if (use_j7_range) {
        if (has_transient_dict_key) flatten_transient_dict_keys();
        j7_ran = ExecuteRangeSortMergeJoinOnGpu(
            state_, build_src, probe_src, build_desc, probe_desc, plan, cap_pairs, d_probe_ids, d_build_ids, res);
    }
    for (int attempt = 0; !j7_ran && attempt < 8; ++attempt) {
        CheckQueryCancelled(state_.exec_ctx.client); std::memset(&res, 0, sizeof(res)); res.capacity_pairs = cap_pairs;
        if (is_mark) {
            if (probe_rows > 0ULL) {
                d_mark_vals.Allocate(probe_rows, state_.device_id);
                d_mark_valid.Allocate(BitmaskWordCount(probe_rows) * sizeof(uint64_t), state_.device_id);
                res.d_mark_values_out = d_mark_vals.As<uint8_t>(); res.d_mark_valid_bits_out = d_mark_valid.As<uint64_t>();
                if (use_probe_fmask) {
                    res.d_probe_row_ids_out = reinterpret_cast<int32_t *>(const_cast<uint64_t *>(probe_src.filter_bitmask.As<uint64_t>()));
                }
            }
        } else if (use_bitmask_out) {
            if (probe_rows > 0ULL) res.d_mark_valid_bits_out = d_semi_bitmask.As<uint64_t>();
        } else {
            if (use_probe_fmask && probe_rows > 0ULL) res.d_mark_valid_bits_out = const_cast<uint64_t *>(probe_src.filter_bitmask.As<uint64_t>());
            if (cap_pairs > 0ULL) {
                d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state_.device_id); res.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
                if (!probe_only) {
                    d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state_.device_id); res.d_build_row_ids_out = d_build_ids.As<int32_t>();
                }
            }
        }
        const int32_t rc = use_spec ? api.join_spec_eval(&build_desc, &probe_desc, &plan, &res, state_.device_id)
                     : api.join_core_eval(&build_desc, &probe_desc, &plan, &res, state_.device_id);
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED && has_transient_dict_key) { flatten_transient_dict_keys(); continue; }
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            const uint64_t next_cap = res.out_match_count;
            if (next_cap > std::numeric_limits<uint64_t>::max() / sizeof(int32_t) || next_cap <= cap_pairs || attempt == 7) ThrowOnJoinStatus(rc);
            cap_pairs = next_cap;
            continue;
        }
        if (rc != TENZZA_JOIN_OK) ThrowOnJoinStatus(rc);
        break;
    }
    RecordExecutedJoinVariant(state_, res.executed_variant); state_.RecordKernelLaunch(1ULL); const uint64_t out_n = res.out_match_count;
    // Preserve the executed `join.*` variant on the active join profiler node so post-filter
    // residual evaluation, presence-flag construction, or row-id remapping never clobbers it.
    const char *const executed_join_variant_id =
        JoinVariantToRegistryId(static_cast<TenzzaJoinVariant>(res.executed_variant));
    struct ScopedKeepJoinProfileVariant {
        GpuProfileCollector *profiler;
        const char *variant_id;
        ~ScopedKeepJoinProfileVariant() noexcept {
            if (profiler != nullptr && variant_id != nullptr && variant_id[0] != '\0') {
                try {
                    profiler->RecordVariantOnActiveNode(variant_id);
                } catch (...) {
                }
            }
        }
    } keep_join_variant{state_.profiler, executed_join_variant_id};
    if (post_filter_non_inner) {
        return FinishPostFilterNonInnerJoinOnGpu(state_, node_, join_kind, flipped_sides, lhs_table, rhs_table, extra_probe_keys,
            extra_build_keys, key_specs, opts.late_override, opts.late_mat_opt, d_probe_ids, d_build_ids, out_n);
    }
    if (is_mark) {
        DeviceTable out; out.row_count = lhs_table.row_count; out.device_id = state_.device_id; out.bindings = node_.output_bindings;
        AppendProjectedClonedCols(lhs_table, node_.left_projection_map, state_.device_id, out); ShareFilterBitmaskMeta(lhs_table, out);
        DeviceColumn mark_col; mark_col.logical_type = LogicalType::BOOLEAN; mark_col.dtype = TENZZA_DTYPE_BOOL;
        mark_col.row_count = lhs_table.row_count; mark_col.has_nulls = (lhs_table.row_count > 0ULL);
        mark_col.device_id = state_.device_id; mark_col.data = std::move(d_mark_vals);
        mark_col.valid_bits = std::move(d_mark_valid); out.columns.push_back(std::move(mark_col));
        return out;
    }
    if (is_semi_anti) {
        if (use_bitmask_out) {
            if (out_n == 0ULL) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
            DeviceTable out; out.row_count = probe_src.row_count; out.device_id = state_.device_id; out.bindings = node_.output_bindings;
            AppendProjectedClonedCols(probe_src, flipped_sides ? node_.right_projection_map : node_.left_projection_map, state_.device_id, out);
            if (out_n < probe_src.row_count) {
                out.has_filter_bitmask = true; out.filter_bitmask = std::move(d_semi_bitmask);
                out.has_filter_surviving_count = true; out.filter_surviving_count = out_n;
            }
            return out;
        }
        DeviceTable out; out.row_count = out_n; out.device_id = state_.device_id; out.bindings = node_.output_bindings;
        const DeviceTable &base_side = flipped_sides ? rhs_table : lhs_table;
        const vector<idx_t> &pmap = flipped_sides ? node_.right_projection_map : node_.left_projection_map;
        const DeviceTable *ov_tbl = (opts.late_override != nullptr)
                ? (flipped_sides ? opts.late_override->orig_rhs : opts.late_override->orig_lhs) : nullptr;
        const DeviceBuffer *ov_ids = (opts.late_override != nullptr)
                ? (flipped_sides ? opts.late_override->d_rhs_orig_ids : opts.late_override->d_lhs_orig_ids) : nullptr;
        const uint64_t ov_rows = (opts.late_override != nullptr)
                ? (flipped_sides ? opts.late_override->rhs_compacted_rows : opts.late_override->lhs_compacted_rows) : 0ULL;
        auto should_eager_semi = [&](const DeviceTable &src_t) -> bool {
            return (opts.late_mat_opt == nullptr) &&
                   ShouldEagerMaterializeJoinOutput(node_, src_t, pmap, nullptr, vector<idx_t>(), out_n, state_.device_id);
        };
        if (ov_tbl != nullptr && ov_ids != nullptr) {
            DeviceBuffer d_mapped = MapCompactedJoinRowIdsOnGpu(state_, *ov_ids, ov_rows, d_probe_ids.As<int32_t>(), out_n, false);
            out = GatherTableProjected(*ov_tbl, pmap, d_mapped.Empty() ? nullptr : &d_mapped, d_mapped.As<int32_t>(), out_n, false, state_.device_id, should_eager_semi(*ov_tbl));
        } else {
            out = GatherTableProjected(base_side, pmap, d_probe_ids.Empty() ? nullptr : &d_probe_ids, d_probe_ids.As<int32_t>(), out_n, false, state_.device_id, should_eager_semi(base_side));
        }
        out.bindings = node_.output_bindings;
        return out;
    }
    const int32_t *d_lhs_ids = swapped ? d_build_ids.As<int32_t>() : d_probe_ids.As<int32_t>();
    const int32_t *d_rhs_ids = swapped ? d_probe_ids.As<int32_t>() : d_build_ids.As<int32_t>();
    const bool lhs_nullable = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || join_kind == TENZZA_JOIN_SINGLE);
    const DeviceTable *eff_lhs_tbl = &lhs_table; const DeviceTable *eff_rhs_tbl = &rhs_table; DeviceBuffer d_mapped_lhs_buf, d_mapped_rhs_buf;
    const int32_t *eff_lhs_ids = d_lhs_ids; const int32_t *eff_rhs_ids = d_rhs_ids;
    if (opts.late_override != nullptr && opts.late_override->orig_lhs != nullptr && opts.late_override->d_lhs_orig_ids != nullptr) {
        eff_lhs_tbl = opts.late_override->orig_lhs;
        if (!(opts.late_override->lhs_compacted_rows == 0ULL && lhs_nullable)) {
            d_mapped_lhs_buf = MapCompactedJoinRowIdsOnGpu(
                state_, *opts.late_override->d_lhs_orig_ids, opts.late_override->lhs_compacted_rows, d_lhs_ids, out_n, lhs_nullable);
            eff_lhs_ids = d_mapped_lhs_buf.As<int32_t>();
        }
    }
    if (opts.late_override != nullptr && opts.late_override->orig_rhs != nullptr && opts.late_override->d_rhs_orig_ids != nullptr) {
        eff_rhs_tbl = opts.late_override->orig_rhs;
        if (!(opts.late_override->rhs_compacted_rows == 0ULL && rhs_nullable)) {
            d_mapped_rhs_buf = MapCompactedJoinRowIdsOnGpu(
                state_, *opts.late_override->d_rhs_orig_ids, opts.late_override->rhs_compacted_rows, d_rhs_ids, out_n, rhs_nullable);
            eff_rhs_ids = d_mapped_rhs_buf.As<int32_t>();
        }
    }
    if (post_filter_residual && out_n > 0ULL) {
        CheckQueryCancelled(state_.exec_ctx.client); std::unordered_set<uint64_t> pred_used;
        const bool have_pred_binds = CollectJoinColRefBindings(*node_.join_predicate, pred_used); DeviceTable combined_pred;
        combined_pred.row_count = out_n; combined_pred.device_id = state_.device_id;
        auto gather_pred_cols = [&](const DeviceTable &src, const int32_t *ids) {
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                if (!have_pred_binds || (c < src.bindings.size() && pred_used.count(PackBindingKey(src.bindings[c])))) {
                    combined_pred.bindings.push_back(src.bindings[c]);
                    combined_pred.columns.push_back(GatherColumn(src.columns[c], ids, out_n, false, state_.device_id));
                }
            }
        };
        gather_pred_cols(*eff_lhs_tbl, eff_lhs_ids); gather_pred_cols(*eff_rhs_tbl, eff_rhs_ids);
        DeviceColumn pred = EvaluateExprOnGpu(state_, combined_pred, *node_.join_predicate, ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state_.device_id);
        DeviceBuffer d_sel_ids(out_n * sizeof(uint32_t), state_.device_id); uint64_t final_n = 0ULL;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                            out_n, d_sel_ids.As<uint32_t>(), &final_n, state_.device_id),
                        "GpuJoinProbeOp:post_filter_select_nonzero");
        state_.RecordKernelLaunch(1ULL);
        if (final_n == 0ULL) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
        DeviceBuffer d_fl = GatherI32BufferOnGpu(state_, eff_lhs_ids, out_n, d_sel_ids.As<int32_t>(), final_n);
        DeviceBuffer d_fr = GatherI32BufferOnGpu(state_, eff_rhs_ids, out_n, d_sel_ids.As<int32_t>(), final_n);
        return AssembleJoinOutputWithLateMat(state_, node_, opts.late_mat_opt, *eff_lhs_tbl, *eff_rhs_tbl,
                                             d_fl, d_fl.As<int32_t>(), d_fr, d_fr.As<int32_t>(), final_n, false, false);
    }
    const DeviceBuffer &lhs_own = (!d_mapped_lhs_buf.Empty()) ? d_mapped_lhs_buf : (swapped ? d_build_ids : d_probe_ids);
    const DeviceBuffer &rhs_own = (!d_mapped_rhs_buf.Empty()) ? d_mapped_rhs_buf : (swapped ? d_probe_ids : d_build_ids);
    return AssembleJoinOutputWithLateMat(state_, node_, opts.late_mat_opt, *eff_lhs_tbl, *eff_rhs_tbl,
                                         lhs_own, eff_lhs_ids, rhs_own, eff_rhs_ids, out_n, lhs_nullable, rhs_nullable);
}

DeviceTable JoinSinkProbeOperator::ExecuteMaterializedJoin(const JoinExecOptions &base_opts, bool allow_aqe_build_first_sip) {
    if (allow_aqe_build_first_sip && CanExecuteSipHashJoin(state_, node_)) {
        DeviceTable sip_out;
        if (ExecuteSipHashJoinWithOpts(state_, node_, &base_opts, sip_out)) return sip_out;
    }
    DeviceTable lhs, rhs;
    std::unique_ptr<ScopedStoreRefPinGuard> lhs_pin, rhs_pin;
    if (!ExecuteIdenticalScanFilterPair(state_, *node_.children[0], *node_.children[1], lhs, rhs)) {
        lhs = ExecuteJoinChildNode(state_, *node_.children[0]); EnsureHostTableUploadedToGpu(state_, lhs);
        lhs_pin.reset(new ScopedStoreRefPinGuard(lhs, nullptr));
        rhs = ExecuteJoinChildNode(state_, *node_.children[1]); EnsureHostTableUploadedToGpu(state_, rhs);
        rhs_pin.reset(new ScopedStoreRefPinGuard(rhs, nullptr));
    } else {
        lhs_pin.reset(new ScopedStoreRefPinGuard(lhs, nullptr));
        rhs_pin.reset(new ScopedStoreRefPinGuard(rhs, nullptr));
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state_.device_id);
    const bool allow_swap = (node_.join_type == JoinType::INNER) && (!phys_plan_.cost_selected || phys_plan_.aqe_fallback.allow_side_swap);
    size_t probe_side = 0u;
    if (node_.join_type == JoinType::RIGHT_SEMI || node_.join_type == JoinType::RIGHT_ANTI) {
        probe_side = 1u;
    } else if (allow_swap && ShouldSwapInnerSidesAtRuntime(hw, lhs, rhs, node_.join_type, RuntimeJoinSideForce::AUTO,
                                                           static_cast<uint32_t>(node_.join_conditions.size()))) { probe_side = 1u; }
    const size_t build_side = 1u - probe_side;
    DeviceTable &probe_cand = (probe_side == 0u) ? lhs : rhs; DeviceTable &build_cand = (build_side == 0u) ? lhs : rhs;
    GpuHashBuildSink build_sink(state_, node_, phys_plan_, static_cast<DeviceId>(state_.device_id),
                                state_.active_stream, base_opts.aqe_driver_opt, base_opts.stats_sink_opt, 0ULL);
    build_sink.SetProbeContext(EffectiveObservedRows(probe_cand), EstimateObservedRowBytes(probe_cand), true);
    build_sink.ConsumeTable(static_cast<DeviceId>(state_.device_id), state_.active_stream, base_opts.stream_slot, std::move(build_cand));
    build_cand = build_sink.FinalizeBuildTable(static_cast<DeviceId>(state_.device_id), state_.active_stream, nullptr, base_opts.stream_ctx_opt);
    const uint64_t obs_build_rows = build_sink.Decision().actual_build_rows;
    if (base_opts.observed_build_rows_out != nullptr) *base_opts.observed_build_rows_out = obs_build_rows;
    const bool sparse_masked_probe = probe_cand.has_filter_bitmask && ((probe_cand.has_filter_surviving_count &&
          probe_cand.filter_surviving_count * 4ULL < probe_cand.row_count) || ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows,
                                             static_cast<uint32_t>(node_.join_conditions.size())));
    const bool direct_probe_mask = CanDirectCoreProbeFilterMask(node_, probe_side, state_.forced_variant) && !sparse_masked_probe;
    DeviceTable thin_lhs, thin_rhs; DeviceBuffer d_lhs_orig_ids, d_rhs_orig_ids; uint64_t lhs_surv = 0ULL, rhs_surv = 0ULL;
    bool use_thin_lhs = false, use_thin_rhs = false, have_ov = false; LateProbePayloadOverride ov;
    const bool lhs_emits = (node_.join_type != JoinType::RIGHT_SEMI && node_.join_type != JoinType::RIGHT_ANTI);
    const bool rhs_emits = (node_.join_type != JoinType::SEMI && node_.join_type != JoinType::ANTI && node_.join_type != JoinType::MARK);
    if (lhs.has_filter_bitmask && !(probe_side == 0u && direct_probe_mask)) {
        if (node_.join_type != JoinType::MARK && LateCompactMaskedJoinSide(state_, node_, 0u, lhs, thin_lhs, d_lhs_orig_ids, lhs_surv)) {
            use_thin_lhs = true;
            if (lhs_emits) { ov.orig_lhs = &lhs; ov.d_lhs_orig_ids = &d_lhs_orig_ids; ov.lhs_compacted_rows = lhs_surv; have_ov = true; }
        } else { EnsureCompactedOnGpu(lhs, state_.device_id); }
    }
    if (rhs.has_filter_bitmask && !(probe_side == 1u && direct_probe_mask)) {
        if (LateCompactMaskedJoinSide(state_, node_, 1u, rhs, thin_rhs, d_rhs_orig_ids, rhs_surv)) {
            use_thin_rhs = true;
            if (rhs_emits) { ov.orig_rhs = &rhs; ov.d_rhs_orig_ids = &d_rhs_orig_ids; ov.rhs_compacted_rows = rhs_surv; have_ov = true; }
        } else { EnsureCompactedOnGpu(rhs, state_.device_id); }
    }
    JoinExecOptions exec_opts = base_opts;
    exec_opts.late_override = have_ov ? &ov : nullptr; exec_opts.breaker_decision_opt = &build_sink.Decision();
    return ExecuteOnTables(use_thin_lhs ? thin_lhs : lhs, use_thin_rhs ? thin_rhs : rhs, exec_opts);
}

// Single exhaustive switch over plan::JoinDispatchKind (ZERO Try* waterfalls).
DeviceTable JoinSinkProbeOperator::Execute(const JoinExecOptions *opts_opt) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    if (state_.forced_variant == "join.partitioned_zeromat") {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant);
    }
    const JoinExecOptions base_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    DeviceTable sq_out;
    switch (phys_plan_.join_dispatch) {
    case JoinDispatchKind::AsofJoin:
        if (node_.kind != ExecNodeKind::ASOF_JOIN) throw InternalException("[OWNER:OPTIMIZER_ROUTE] AsofJoin dispatch requires ASOF_JOIN node");
        { ScopedActivePlanGuard rp(state_, nullptr); return ExecuteAsofJoinNode(state_, node_); }
    case JoinDispatchKind::DelimJoin:
        if (node_.kind != ExecNodeKind::DELIM_JOIN) throw InternalException("[OWNER:OPTIMIZER_ROUTE] DelimJoin dispatch requires DELIM_JOIN node");
        return ExecuteDelimJoin(&base_opts);
    case JoinDispatchKind::RowIdPointLookup:
        return ExecuteRowIdPointLookupJoin(state_, node_, phys_plan_.row_id_lookup, base_opts);
    case JoinDispatchKind::SipHash:
        if (node_.has_scalar_subquery_rhs && ExecuteScalarSubqueryJoinRhs(state_, node_, sq_out)) return sq_out;
        if (!IsJoinTier1Base(state_, &phys_plan_) && state_.forced_variant.empty() && CanExecuteSipHashJoin(state_, node_)) {
            DeviceTable sip_out; if (ExecuteSipHashJoinWithOpts(state_, node_, &base_opts, sip_out)) return sip_out;
        }
        return ExecuteMaterializedJoin(base_opts, false);
    case JoinDispatchKind::DisjunctiveEqui:
    case JoinDispatchKind::RangeSortMerge:
        if (node_.has_scalar_subquery_rhs && ExecuteScalarSubqueryJoinRhs(state_, node_, sq_out)) return sq_out;
        return ExecuteMaterializedJoin(base_opts, false);
    case JoinDispatchKind::SemiAntiExtremal:
    case JoinDispatchKind::ResidualRewrite:
        if (node_.has_scalar_subquery_rhs && ExecuteScalarSubqueryJoinRhs(state_, node_, sq_out)) return sq_out;
        return ExecuteMaterializedJoin(base_opts, true);
    case JoinDispatchKind::ZeroMatStar:
    case JoinDispatchKind::PartitionedHash:
    case JoinDispatchKind::StandardHashJoin:
        if (node_.original_type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN) { ScopedActivePlanGuard rp(state_, nullptr); return ExecutePositionalJoinNode(state_, node_); }
        if (node_.has_scalar_subquery_rhs && ExecuteScalarSubqueryJoinRhs(state_, node_, sq_out)) return sq_out;
        return ExecuteMaterializedJoin(base_opts, true);
    }
    throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled JoinDispatchKind in JoinSinkProbeOperator");
}

DeviceTable JoinSinkProbeOperator::ExecuteDelimJoin(const JoinExecOptions *opts_opt) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    const JoinExecOptions base_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    {
        DeviceTable flat_out;
        if (FlattenCorrelatedSemiAntiDelimJoinWithOpts(state_, node_, &base_opts, flat_out)) return flat_out;
    }
    const size_t producer_idx = node_.delim_flipped ? 1u : 0u, consumer_idx = node_.delim_flipped ? 0u : 1u;
    DeviceTable producer_table = ExecuteJoinChildNode(state_, *node_.children[producer_idx]); EnsureHostTableUploadedToGpu(state_, producer_table);
    ScopedStoreRefPinGuard producer_pin(producer_table, nullptr);
    bool delim_exprs_direct = true;
    for (size_t i = 0u; i < node_.duplicate_eliminated_columns.size(); ++i) {
        if (!node_.duplicate_eliminated_columns[i]) { delim_exprs_direct = false; break; }
        const ExpressionClass cls = node_.duplicate_eliminated_columns[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF && cls != ExpressionClass::BOUND_CONSTANT) {
            delim_exprs_direct = false;
            break;
        }
    }
    if (producer_table.has_filter_bitmask && !(delim_exprs_direct && CanDirectCoreProbeFilterMask(node_, producer_idx, state_.forced_variant))) {
        EnsureCompactedOnGpu(producer_table, state_.device_id);
    }
    std::unique_ptr<PipelineStreamContext> local_stream_ctx;
    PipelineStreamContext *eff_stream_ctx = base_opts.stream_ctx_opt;
    if (eff_stream_ctx == nullptr) {
        local_stream_ctx.reset(new PipelineStreamContext(static_cast<DeviceId>(state_.device_id), 1u, state_.cancel_token_handle));
        eff_stream_ctx = local_stream_ctx.get();
    }
    PipelineBufferRegistry local_registry; DeviceTable consumer_table;
    pipeline_detail::ScopedStreamSyncFirstGuard delim_sync_guard(*eff_stream_ctx);
    PipelineBufferRegistry &active_reg = (base_opts.registry_opt != nullptr) ? *base_opts.registry_opt : local_registry;
    const uint32_t delim_buf_id = kDefaultDelimBufferId + static_cast<uint32_t>(state_.delim_stack.size());
    const uint32_t n_consumers = std::max<uint32_t>(1u, DelimDistinctSink::CountDelimGetConsumers(*node_.children[consumer_idx]));
    DelimDistinctSink delim_sink(state_, node_, static_cast<DeviceId>(state_.device_id), state_.active_stream, eff_stream_ctx);
    delim_sink.SetPublishConfig(delim_buf_id, n_consumers);
    delim_sink.ConsumeProducerTable(static_cast<DeviceId>(state_.device_id), state_.active_stream, base_opts.stream_slot, producer_table);
    delim_sink.Finalize(static_cast<DeviceId>(state_.device_id), state_.active_stream, active_reg);
    if (base_opts.observed_build_rows_out != nullptr) *base_opts.observed_build_rows_out = delim_sink.DistinctRowCount();
    {
        const PipelineBufferRegistry::Entry *entry = active_reg.AcquireReadOnly(delim_buf_id);
        if (entry == nullptr) throw InternalException("[OWNER:EXECUTOR_EXEC] DelimDistinctSink failed to publish deduplicated delim buffer");
        struct DelimRelGuard {
            PipelineBufferRegistry &reg; PipelineStreamContext *ctx; uint32_t bid, slot, max_iters;
            ~DelimRelGuard() noexcept {
                if (!ctx) return;
                try {
                    for (uint32_t i = 0u; i < max_iters && reg.HasBuffer(bid); ++i) {
                        if (reg.ReleaseConsumer(bid, *ctx, slot)) break;
                    }
                } catch (...) { ctx->SyncAllNoThrow(); }
            }
        } rel_guard{active_reg, eff_stream_ctx, delim_buf_id, base_opts.stream_slot, n_consumers + 1u};
        ScopedDelimStackEntryGuard stack_guard(state_.delim_stack, &entry->table);
        consumer_table = ExecuteJoinChildNode(state_, *node_.children[consumer_idx]);
    }
    EnsureHostTableUploadedToGpu(state_, consumer_table);
    ScopedStoreRefPinGuard consumer_pin(consumer_table, nullptr);
    EnsureCompactedOnGpu(consumer_table, state_.device_id);
    if (consumer_table.row_count == 0ULL && state_.forced_variant.empty()) {
        const bool empty_out = (node_.join_type == JoinType::INNER) || (node_.join_type == JoinType::SEMI && !node_.delim_flipped) ||
            (node_.join_type == JoinType::RIGHT_SEMI && node_.delim_flipped);
        if (empty_out) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
        const bool pass_prod_anti = (node_.join_type == JoinType::ANTI && !node_.delim_flipped) ||
            (node_.join_type == JoinType::RIGHT_ANTI && node_.delim_flipped);
        if (pass_prod_anti) {
            DeviceTable res; res.row_count = producer_table.row_count; res.device_id = state_.device_id; res.bindings = node_.output_bindings;
            AppendProjectedClonedCols(producer_table,
                node_.delim_flipped ? node_.right_projection_map : node_.left_projection_map, state_.device_id, res);
            ShareFilterBitmaskMeta(producer_table, res);
            return res;
        }
    }
    ScopedSipBloomFilter delim_bloom; const TenzzaJoinBloomFilterHandle *pass_bloom = nullptr;
    const bool is_tier1 = IsJoinTier1Base(state_, &phys_plan_);
    const GpuHardwareCostProfile delim_hw = QueryGpuHardwareCostProfile(state_.device_id);
    const uint32_t delim_num_keys = std::max<uint32_t>(1u, static_cast<uint32_t>(node_.join_conditions.size()));
    const uint64_t obs_prod_rows = EffectiveObservedRows(producer_table);
    const bool consumer_is_build = (!node_.delim_flipped && (node_.join_type == JoinType::INNER || node_.join_type == JoinType::SEMI ||
          node_.join_type == JoinType::ANTI)) || (node_.delim_flipped &&
         (node_.join_type == JoinType::RIGHT_SEMI || node_.join_type == JoinType::RIGHT_ANTI));
    if (!is_tier1 && state_.forced_variant.empty() && consumer_is_build &&
        consumer_table.row_count > 4096ULL &&
        ExceedsHardwareL2JoinBuildThreshold(delim_hw, consumer_table.row_count, delim_num_keys) &&
        ShouldEnableRuntimeSipBloom(delim_hw, consumer_table.row_count, obs_prod_rows) &&
        BuildEquiSipBloomOnTable(state_, node_, consumer_table, static_cast<int>(consumer_idx),
                                 delim_bloom, state_.device_id) && delim_bloom.handle.bloom_fp_pct <= 50u) {
        pass_bloom = &delim_bloom.handle;
        EmitJoinAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "runtime_sip_activate",
                           "DelimJoin", "HashJoinSipPushdown", consumer_table.row_count,
                           "build_side_measured_delim_sip_bloom");
    }
    JoinExecOptions exec_opts = base_opts; exec_opts.sip_bloom = pass_bloom; exec_opts.sip_bloom_on_lhs = node_.delim_flipped;
    if (node_.delim_flipped) return ExecuteOnTables(consumer_table, producer_table, exec_opts);
    return ExecuteOnTables(producer_table, consumer_table, exec_opts);
}

// GpuJoinProbeOp Static Facade
DeviceTable GpuJoinProbeOp::ExecuteJoinOnTables(ExecRuntimeState &st, const ExecNode &n, const DeviceTable &l, const DeviceTable &r, const JoinExecOptions &o) { return JoinSinkProbeOperator(st, n).ExecuteOnTables(l, r, o); }
DeviceTable GpuJoinProbeOp::ExecuteJoinNode(ExecRuntimeState &st, const ExecNode &n, const JoinExecOptions *o) { return JoinSinkProbeOperator(st, n).Execute(o); }
DeviceTable GpuJoinProbeOp::ExecuteDelimJoinNode(ExecRuntimeState &st, const ExecNode &n, const JoinExecOptions *o) { return JoinSinkProbeOperator(st, n).ExecuteDelimJoin(o); }

// Pipeline Stage Entrypoint for GpuPipelineExecutor
namespace join_sink_detail {
bool LateCompactMaskedJoinSide(ExecRuntimeState &state, const ExecNode &node, size_t side_idx, DeviceTable &orig_tbl,
                               DeviceTable &thin_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out) {
    if (!orig_tbl.has_filter_bitmask || orig_tbl.columns.size() < 2u || node.join_conditions.empty()) return false;
    std::unordered_set<uint64_t> ref_binds;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const Expression *ex = (side_idx == 0u) ? node.join_conditions[k].left.get() : node.join_conditions[k].right.get();
        if (!ex || !CollectJoinColRefBindings(*ex, ref_binds)) return false;
    }
    if ((node.join_predicate && !CollectJoinColRefBindings(*node.join_predicate, ref_binds)) || ref_binds.empty()) return false;
    std::vector<size_t> ref_cols;
    for (size_t c = 0u; c < orig_tbl.bindings.size() && c < orig_tbl.columns.size(); ++c)
        if (ref_binds.count(PackBindingKey(orig_tbl.bindings[c]))) ref_cols.push_back(c);
    if (ref_cols.empty() || ref_cols.size() >= orig_tbl.columns.size()) return false;
    surviving_out = 0ULL;
    if (orig_tbl.has_filter_surviving_count && !orig_tbl.filter_surviving_count) d_surv_ids_out.Reset();
    else if (orig_tbl.has_filter_surviving_count && !orig_tbl.filter_surviving_row_ids.Empty()) { surviving_out = orig_tbl.filter_surviving_count; d_surv_ids_out = orig_tbl.filter_surviving_row_ids.Share(); }
    else {
        const uint64_t alloc_n = orig_tbl.has_filter_surviving_count ? std::max<uint64_t>(1ULL, orig_tbl.filter_surviving_count) : orig_tbl.row_count;
        d_surv_ids_out.Allocate(alloc_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, orig_tbl.filter_bitmask.As<uint64_t>(), orig_tbl.row_count, d_surv_ids_out.As<uint32_t>(), &surviving_out, state.device_id), "GpuJoinProbeOp:late_compact_select_nonzero");
        state.RecordKernelLaunch(1ULL);
    }
    if (surviving_out == orig_tbl.row_count) { orig_tbl.has_filter_bitmask = false; orig_tbl.filter_bitmask.Reset(); orig_tbl.has_filter_surviving_count = false; return false; }
    thin_out.row_count = surviving_out; thin_out.device_id = state.device_id; thin_out.bindings.reserve(ref_cols.size()); thin_out.columns.reserve(ref_cols.size());
    for (size_t i = 0u; i < ref_cols.size(); ++i) {
        const size_t c = ref_cols[i]; thin_out.bindings.push_back(orig_tbl.bindings[c]);
        thin_out.columns.push_back(!surviving_out ? AllocateDeviceColumn(orig_tbl.columns[c].logical_type, orig_tbl.columns[c].dtype, 0ULL, 0ULL, true, state.device_id)
                                                  : GatherColumn(orig_tbl.columns[c], d_surv_ids_out.As<int32_t>(), surviving_out, false, state.device_id));
    }
    return true;
}
bool ExecuteStarJoinAggStageProbe(ExecRuntimeState &state, const ExecNode &root_node, AqeRuntimeDriver *aqe_opt, DeviceTable &out_table, uint64_t &observed_build_rows_out, uint64_t &observed_out_rows_out);
bool ExecuteJoinStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node, PipelineStreamContext &stream_ctx, PipelineBufferRegistry &registry,
                                AqeRuntimeDriver *aqe_driver_opt, DeviceTable &out_table, uint64_t &observed_build_rows_out, uint64_t &observed_out_rows_out) {
    observed_build_rows_out = 0ULL; observed_out_rows_out = 0ULL;
    // Declare GPU stage_out strictly BEFORE sync_guard so StreamRing sync runs before GPU frees.
    DeviceTable stage_out; pipeline_detail::ScopedStreamSyncFirstGuard sync_guard(stream_ctx);
    if (ExecuteStarJoinAggStageProbe(state, root_node, aqe_driver_opt, stage_out, observed_build_rows_out, observed_out_rows_out)) { out_table = std::move(stage_out); return true; }
    std::vector<const ExecNode *> outer_projs; const ExecNode *target = nullptr;
    if (!UnwindOuterProjsToJoin(root_node, outer_projs, target) || !target) return false;
    {
        ScopedActivePlanGuard plan_guard(state, &target->phys_plan);
        JoinExecOptions opts; opts.aqe_driver_opt = aqe_driver_opt; opts.stream_ctx_opt = &stream_ctx; opts.registry_opt = &registry; opts.stream_slot = 0u; opts.observed_build_rows_out = &observed_build_rows_out;
        stage_out = GpuJoinProbeOp::ExecuteJoinNode(state, *target, &opts);
    }
    for (size_t p = outer_projs.size(); p > 0u; --p) { ScopedActivePlanGuard proj_guard(state, &outer_projs[p - 1u]->phys_plan); stage_out = ExecuteProjectionNodeWithInput(state, *outer_projs[p - 1u], std::move(stage_out)); }
    observed_out_rows_out = EffectiveObservedRows(stage_out); out_table = std::move(stage_out); return true;
}
} // namespace join_sink_detail
} // namespace tenzza
} // namespace duckdb
