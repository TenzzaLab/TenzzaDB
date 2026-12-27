// SPDX-License-Identifier: Apache-2.0
// First-Class Fused Stage Operator (`FusedStageOp` + `FusedStageDescriptor`) & Shared Helpers:
//   - Consumes planner-stamped `PhysicalNodePlan` (`ExecutionTier`, `ExprExecTier`,
//     `AotTemplateId`, `fallback_expr_tier`, `StringStrategy`)
//   - Dispatches Planner-Selected AOT (`TinyAlu`, E2 AOT, E1 Lift) / E5 JIT / E4 / E3
//     with automatic E3/E4 fallback on `TENZZA_EXPR_ERR_UNSUPPORTED` (Metal 4 / stub parity)
//   - Enforces SC-06 fail-closed `INELIGIBLE_FORCED_VARIANT` & 1-ULP DECIMAL->F64 guard
//   - Consolidates `AqeOverflowRetry` + `FlatVarcharOverflowException` chunked streaming
//     with deferred post-success `[OWNER:AQE_RUNTIME]` trigger attribution
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO mutable statics;
// ZERO static estimates (SC-19b); ZERO non-alias Try* decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/expr_eval.hpp"
#include "plan/exec_ir.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_cast_policy.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Pure declarative Descriptor Facet for first-class cross-op `FusedStageOp`.
struct FusedStageDescriptor {
    ExprExecTier expr_tier = ExprExecTier::E3BytecodeVM;
    ExprExecTier fallback_expr_tier = ExprExecTier::E3BytecodeVM;
    AotTemplateId aot_template = AotTemplateId::None;
    AotGateClass aot_gate_class = AotGateClass::None;
    DataFeatureTrust data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
    StringStrategy string_strategy = StringStrategy::FlatMaterialized;
    GpuFusionBoundaryKind fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
    bool supports_aqe = false;
};

namespace fused_stage_op {

inline uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m / b) ? m : (a * b);
}

inline uint64_t SaturatingAddU64(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m - b) ? m : (a + b);
}

inline void EmitFusedAqeTrigger(GpuProfileCollector *prof, uint32_t stage_id, const char *trig,
                                const char *from_s, const char *to_s, uint64_t est_rows,
                                uint64_t actual_rows, const std::string &detail) {
    if (!prof) return;
    if (from_s && to_s && std::strcmp(from_s, to_s) == 0) return;
    AqeTriggerRecord rec;
    rec.stage_id = stage_id;
    rec.trigger_kind = trig ? trig : "LiveVramHeadroom";
    rec.from_strategy = from_s ? from_s : "";
    rec.to_strategy = to_s ? to_s : "";
    rec.estimated_rows = est_rows;
    rec.actual_rows = actual_rows;
    rec.reason = std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " " + detail;
    prof->RecordAqeTrigger(rec);
}

struct FusedStageExecContext {
    ExecRuntimeState &state;
    DeviceId device_id;
    TenzzaStream stream;
    const PhysicalNodePlan *plan;

    explicit FusedStageExecContext(ExecRuntimeState &st, const PhysicalNodePlan *plan_opt = nullptr)
        : state(st), device_id(static_cast<DeviceId>(st.device_id)), stream(st.active_stream),
          plan(plan_opt != nullptr ? plan_opt : st.active_node_plan) {}

    ExecutionTier EffectiveTier() const {
        if (plan != nullptr && plan->execution_tier == ExecutionTier::Tier1Base) {
            return ExecutionTier::Tier1Base;
        }
        return state.EffectiveExecutionTier();
    }
};

struct RuntimeExprDispatchPlan {
    ExecutionTier tier;
    ExprExecTier expr_tier;
    ExprExecTier fallback_expr_tier;
    AotTemplateId aot_template;
    bool use_e4_microtile;
    bool set_tier1_expr_flag;
    bool allow_tiny_alu_fallback;
    bool block_e5_jit_compile;

    RuntimeExprDispatchPlan()
        : tier(ExecutionTier::Tier2Spec), expr_tier(ExprExecTier::E3BytecodeVM),
          fallback_expr_tier(ExprExecTier::E3BytecodeVM), aot_template(AotTemplateId::None),
          use_e4_microtile(false), set_tier1_expr_flag(false), allow_tiny_alu_fallback(false),
          block_e5_jit_compile(false) {}
};

struct AotStageExecParams {
    const TenzzaExprLiftSpec *lift_spec;
    int64_t aot_param0;
    int64_t aot_param1;
    bool has_explicit_aot_params;
    double *h_scalar_sum_out;

    AotStageExecParams()
        : lift_spec(nullptr), aot_param0(0LL), aot_param1(0LL), has_explicit_aot_params(false),
          h_scalar_sum_out(nullptr) {}
};

struct CompiledExprStageResult {
    int32_t rc;
    const char *variant_id;
    const char *operator_family;

    CompiledExprStageResult()
        : rc(TENZZA_EXPR_ERR_UNSUPPORTED), variant_id("expr.e3_bytecode_vm"),
          operator_family("expr_bytecode_vm") {}
};

inline bool HasScaledDecimalToF64Cast(const TenzzaExprProgramDesc &prog) {
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        if ((ins.opcode == TENZZA_EOP_CAST || ins.opcode == TENZZA_EOP_TRY_CAST) &&
            (ins.flags & expr_cast::kLogicalCast) != 0u && ins.result_type == TENZZA_DTYPE_F64) {
            const expr_cast::Spec sp = expr_cast::Decode(ins.imm_u64);
            if (sp.src == expr_cast::DECIMAL && sp.src_scale > 0u) return true;
        }
    }
    return false;
}

inline RuntimeExprDispatchPlan ResolveRuntimeExprDispatchPlan(
    const FusedStageExecContext &ctx, const TenzzaExprProgramDesc &prog,
    bool has_i128_or_varchar_or_wide_regs, bool has_decimal_to_f64_cast, bool allow_e5_jit_shape,
    bool inputs_tiny_ok = true, uint64_t row_count = 0ULL,
    TenzzaExprVariantHint hint = TENZZA_EXPR_VARIANT_AUTO) {
    RuntimeExprDispatchPlan dp;
    const ExecutionTier tier = ctx.EffectiveTier();
    const std::string &fv = ctx.state.forced_variant;
    dp.tier = tier;
    dp.fallback_expr_tier =
        (ctx.plan != nullptr) ? ctx.plan->fallback_expr_tier : ExprExecTier::E3BytecodeVM;
    dp.use_e4_microtile = has_i128_or_varchar_or_wide_regs ||
                          (hint == TENZZA_EXPR_VARIANT_E4_MICROTILE) ||
                          (fv == "expr.e4_microtile");

    if (tier == ExecutionTier::Tier1Base) {
        if (fv == "expr.tiny_alu" || fv == "expr.e5_jit") {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + fv +
                                          " (disabled under Tier1Base)");
        }
        dp.set_tier1_expr_flag = true;
        return dp;
    }

    dp.set_tier1_expr_flag = (ctx.plan != nullptr && ctx.plan->set_disable_spec_expr_flag);
    const bool tiny_bounds_ok =
        (GetExprEvalTinyAluFn() != nullptr) && inputs_tiny_ok && !has_decimal_to_f64_cast &&
        prog.num_instructions > 0u && prog.num_instructions <= 48u && prog.max_live_regs <= 8u &&
        prog.output_reg < 8u && prog.output_dtype <= TENZZA_DTYPE_BOOL && ((prog.flags & 3u) == 0u);
    const bool tiny_ok = tiny_bounds_ok && !has_i128_or_varchar_or_wide_regs;
    const bool jit_avail =
        (GetExprJitEvalFn() != nullptr) && prog.num_instructions > 0u && allow_e5_jit_shape;

    if (fv == "expr.e5_jit") {
        if (jit_avail) { dp.expr_tier = ExprExecTier::E5WholeStageJit; dp.block_e5_jit_compile = true; }
        return dp;
    }
    if (fv == "expr.tiny_alu") {
        if (tiny_bounds_ok) { dp.expr_tier = ExprExecTier::AotCompiled; dp.aot_template = AotTemplateId::TinyAlu; }
        return dp;
    }
    if (fv == "expr.e4_microtile" || fv == "expr.e3_bytecode_vm") return dp;

    if (ctx.plan != nullptr && ctx.plan->cost_selected) {
        if (ctx.plan->selected_variant == "expr.e4_microtile") dp.use_e4_microtile = true;
        const bool try_tiny = tiny_ok && !dp.use_e4_microtile;
        if (ctx.plan->expr_tier == ExprExecTier::E5WholeStageJit) {
            if (jit_avail) { dp.expr_tier = ExprExecTier::E5WholeStageJit; dp.allow_tiny_alu_fallback = try_tiny; }
            else if (try_tiny) { dp.expr_tier = ExprExecTier::AotCompiled; dp.aot_template = AotTemplateId::TinyAlu; }
            else dp.expr_tier = dp.fallback_expr_tier;
            return dp;
        }
        if (ctx.plan->expr_tier == ExprExecTier::AotCompiled &&
            ctx.plan->aot_template != AotTemplateId::None) {
            if (ctx.plan->aot_template == AotTemplateId::TinyAlu) {
                if (try_tiny) { dp.expr_tier = ExprExecTier::AotCompiled; dp.aot_template = AotTemplateId::TinyAlu; }
                else dp.expr_tier = dp.fallback_expr_tier;
            } else {
                dp.expr_tier = ExprExecTier::AotCompiled;
                dp.aot_template = ctx.plan->aot_template;
                dp.allow_tiny_alu_fallback = try_tiny;
            }
            return dp;
        }
        return dp;
    }

    const bool prefer_e5 =
        (ctx.state.active_fusion_boundary == GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT);
    const bool suppress_e5 =
        (ctx.state.active_fusion_boundary == GpuFusionBoundaryKind::FUSION_LEAN_AOT);
    const bool try_tiny = tiny_ok && !dp.use_e4_microtile;
    if (jit_avail && !suppress_e5 &&
        (prefer_e5 || !try_tiny || (row_count >= 4096ULL && prog.num_instructions >= 6u))) {
        dp.expr_tier = ExprExecTier::E5WholeStageJit;
        dp.allow_tiny_alu_fallback = try_tiny;
        return dp;
    }
    if (try_tiny) { dp.expr_tier = ExprExecTier::AotCompiled; dp.aot_template = AotTemplateId::TinyAlu; }
    return dp;
}

inline CompiledExprStageResult ExecuteCompiledExprStage(
    const FusedStageExecContext &ctx, const RuntimeExprDispatchPlan &dispatch,
    const StringExprEngineApiTable &api, const TenzzaExprProgramDesc &prog,
    const std::vector<const DeviceColumn *> &compact_inputs,
    std::vector<TenzzaColumnView> &in_views, bool any_fixed_store_ref, DeviceColumn &dst,
    TenzzaColumnView &dst_view, const AotStageExecParams *aot_params = nullptr) {
    TenzzaExprProgramDesc eff_prog = prog;
    if (dispatch.set_tier1_expr_flag) eff_prog.flags |= TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS;
    else eff_prog.flags &= ~static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS);

    const int32_t dev_id = static_cast<int32_t>(ctx.device_id);
    const uint32_t num_in = static_cast<uint32_t>(in_views.size());
    const TenzzaColumnView *in_ptr = in_views.empty() ? nullptr : &in_views[0];
    CompiledExprStageResult res;
    res.variant_id = dispatch.use_e4_microtile ? "expr.e4_microtile" : "expr.e3_bytecode_vm";
    res.operator_family = dispatch.use_e4_microtile ? "expr_microtile" : "expr_bytecode_vm";

    auto finalize_tier = [&](int32_t trc, const char *vid, const char *fam) -> int32_t {
        if (trc == TENZZA_EXPR_ERR_UNSUPPORTED) dst_view = dst.MakeMutableView();
        else { res.variant_id = vid; res.operator_family = fam; }
        return trc;
    };
    auto materialize_store_refs = [&](std::vector<DeviceColumn> &holders,
                                      std::vector<TenzzaColumnView> &views_out) {
        holders.reserve(compact_inputs.size());
        views_out.clear(); views_out.reserve(compact_inputs.size());
        for (size_t i = 0u; i < compact_inputs.size(); ++i) {
            if (compact_inputs[i]->IsStoreRef()) {
                holders.push_back(MaterializeStoreRefToFlatOnGpu(*compact_inputs[i], dev_id));
                views_out.push_back(holders.back().MakeView());
            } else views_out.push_back(compact_inputs[i]->MakeView());
        }
    };
    auto run_tiny_alu = [&]() -> int32_t {
        const TenzzaExprEvalTinyAluAccessorFn tiny_fn = GetExprEvalTinyAluFn();
        if (tiny_fn == nullptr) return TENZZA_EXPR_ERR_UNSUPPORTED;
        return finalize_tier(tiny_fn(&eff_prog, in_ptr, num_in, nullptr, &dst_view, dev_id),
                             "expr.tiny_alu", "expression_get");
    };
    auto invoke_e3_or_e4 = [&]() -> int32_t {
        const TenzzaColumnView *cur_in = in_views.empty() ? nullptr : &in_views[0];
        return dispatch.use_e4_microtile
                   ? api.expr_eval_microtile(&eff_prog, cur_in, num_in, nullptr, 0u, &dst_view, dev_id)
                   : api.expr_eval_vm(&eff_prog, cur_in, num_in, nullptr, 0u, &dst_view, dev_id);
    };

    int32_t rc = TENZZA_EXPR_ERR_UNSUPPORTED;
    switch (dispatch.expr_tier) {
    case ExprExecTier::AotCompiled: {
        switch (dispatch.aot_template) {
        case AotTemplateId::TinyAlu:
            rc = run_tiny_alu();
            break;
        case AotTemplateId::CondAffineSum:
        case AotTemplateId::ExtractYear:
        case AotTemplateId::DateTruncMin:
        case AotTemplateId::DecimalDiscountRevenue: {
            if (api.expr_eval_aot != nullptr) {
                int32_t c_tpl = -1; int64_t p0 = 0LL, p1 = 0LL;
                if (aot_params != nullptr && aot_params->has_explicit_aot_params) {
                    p0 = aot_params->aot_param0; p1 = aot_params->aot_param1;
                    c_tpl = (dispatch.aot_template == AotTemplateId::CondAffineSum)
                                ? TENZZA_AOT_CONDITIONAL_AFFINE_SUM
                                : ((dispatch.aot_template == AotTemplateId::ExtractYear)
                                       ? TENZZA_AOT_TEMPORAL_EXTRACT_YEAR
                                       : ((dispatch.aot_template == AotTemplateId::DateTruncMin)
                                              ? TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN
                                              : TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE));
                } else if (dispatch.aot_template == AotTemplateId::DateTruncMin && num_in == 1u &&
                           eff_prog.num_instructions == 2u &&
                           eff_prog.instructions[0].opcode == TENZZA_EOP_COLUMN &&
                           eff_prog.instructions[1].opcode == TENZZA_EOP_DATE_TRUNC_MINUTE &&
                           in_views[0].storage_kind == TENZZA_STORAGE_FLAT &&
                           in_views[0].dtype == TENZZA_DTYPE_I64 &&
                           dst_view.dtype == TENZZA_DTYPE_I64) {
                    c_tpl = TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN;
                }
                if (c_tpl >= 0) {
                    std::vector<TenzzaColumnView> aot_views = in_views;
                    for (size_t i = 0u; i < aot_views.size(); ++i)
                        if (aot_views[i].has_nulls == 0u) aot_views[i].d_valid_bits = nullptr;
                    const TenzzaColumnView *aot_in_ptr = aot_views.empty() ? nullptr : &aot_views[0];
                    rc = finalize_tier(
                        api.expr_eval_aot(c_tpl, aot_in_ptr, num_in, p0, p1, &dst_view,
                                          aot_params ? aot_params->h_scalar_sum_out : nullptr, dev_id),
                        "expr.e2_tilelang_aot", "expression_get");
                }
            }
            if (rc == TENZZA_EXPR_ERR_UNSUPPORTED && dispatch.allow_tiny_alu_fallback) rc = run_tiny_alu();
            break;
        }
        case AotTemplateId::LinearSumLift:
        case AotTemplateId::RleEvalLift:
        case AotTemplateId::DictDomainLift: {
            if (api.expr_eval_lift != nullptr && aot_params != nullptr && aot_params->lift_spec != nullptr) {
                rc = finalize_tier(
                    api.expr_eval_lift(&eff_prog, aot_params->lift_spec, in_ptr, num_in, &dst_view,
                                       aot_params->h_scalar_sum_out, dev_id),
                    "expr.e1_lift", "expression_get");
            }
            if (rc == TENZZA_EXPR_ERR_UNSUPPORTED && dispatch.allow_tiny_alu_fallback) rc = run_tiny_alu();
            break;
        }
        default: break;
        }
        break;
    }
    case ExprExecTier::E5WholeStageJit: {
        const TenzzaExprJitEvalAccessorFn jit_fn = GetExprJitEvalFn();
        if (jit_fn != nullptr) {
            std::vector<DeviceColumn> jit_flat;
            std::vector<TenzzaColumnView> jit_views;
            const TenzzaColumnView *jit_in_ptr = in_ptr;
            if (dispatch.block_e5_jit_compile && any_fixed_store_ref) {
                materialize_store_refs(jit_flat, jit_views);
                jit_in_ptr = jit_views.empty() ? nullptr : &jit_views[0];
            }
            const int32_t jrc =
                jit_fn(&eff_prog, jit_in_ptr, num_in, nullptr, 0u,
                       dispatch.block_e5_jit_compile ? 1u : 0u, &dst_view, dev_id);
            const int32_t norm_rc =
                (jrc == TENZZA_EXPR_JIT_HIT_EXECUTED)
                    ? TENZZA_EXPR_OK
                    : ((jrc == TENZZA_EXPR_JIT_MISS_ENQUEUED || jrc == TENZZA_EXPR_JIT_UNAVAILABLE ||
                        jrc == TENZZA_EXPR_JIT_COMPILE_FAILED)
                           ? TENZZA_EXPR_ERR_UNSUPPORTED : jrc);
            rc = finalize_tier(norm_rc, "expr.e5_jit", "expression_get");
        }
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED && dispatch.allow_tiny_alu_fallback) rc = run_tiny_alu();
        break;
    }
    case ExprExecTier::E3BytecodeVM:
        break;
    }

    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        res.variant_id = dispatch.use_e4_microtile ? "expr.e4_microtile" : "expr.e3_bytecode_vm";
        res.operator_family = dispatch.use_e4_microtile ? "expr_microtile" : "expr_bytecode_vm";
        rc = invoke_e3_or_e4();
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED && any_fixed_store_ref) {
            std::vector<DeviceColumn> fallback_flat;
            materialize_store_refs(fallback_flat, in_views);
            dst_view = dst.MakeMutableView();
            rc = invoke_e3_or_e4();
        }
    }
    res.rc = rc;
    return res;
}

struct StringExecPolicy {
    ExecutionTier tier;
    StringStrategy strategy;
    bool force_flat_str;
    bool allow_transient_dict;
    bool allow_fused_string_chain;
    bool allow_compressed_slice_chain;
    bool allow_compressed_empty_bitmask;
    bool allow_direct_slice_stream;
    bool allow_anchored_delim_capture;
    bool allow_literal_regexp_replace;
    bool force_unicode_case_2pass;
    bool force_regex_nfa;
    bool tier1_bounded_chunking;
};

inline StringExecPolicy ResolveStringExecPolicy(const FusedStageExecContext &ctx) {
    StringExecPolicy p;
    p.tier = ctx.EffectiveTier();
    const bool is_t1 = (p.tier == ExecutionTier::Tier1Base);
    const std::string &fv = ctx.state.forced_variant;
    p.force_flat_str = (fv == "str.s2_flat");
    p.strategy = (ctx.plan != nullptr)
                     ? ctx.plan->string_strategy
                     : ((is_t1 || p.force_flat_str) ? StringStrategy::FlatMaterialized
                                                    : StringStrategy::CompressedNative);
    p.allow_transient_dict = !is_t1 && !p.force_flat_str;
    p.allow_fused_string_chain = !is_t1 && fv.empty();
    p.allow_compressed_slice_chain = !is_t1 && !p.force_flat_str && fv.empty();
    p.allow_compressed_empty_bitmask = !is_t1 && (fv.empty() || fv == "str.s1_compressed");
    p.allow_direct_slice_stream = !is_t1 && fv.empty();
    p.allow_anchored_delim_capture = !is_t1;
    p.allow_literal_regexp_replace = !is_t1;
    p.force_unicode_case_2pass = is_t1 || (fv == "str.unicode_case_2pass");
    p.force_regex_nfa = is_t1 || (fv == "str.regex_nfa");
    p.tier1_bounded_chunking = is_t1;
    return p;
}

template <typename AttemptFn>
inline void ExecuteChunkedWithAqeOverflowRetry(const FusedStageExecContext &ctx,
                                               uint64_t &want_inout, uint64_t &adaptive_chunk_inout,
                                               uint64_t min_chunk_rows, uint64_t align_rows,
                                               const char *stage_label, AttemptFn attempt_fn) {
    AqeRuntimeDriver aqe_driver(nullptr, ctx.state.profiler, ctx.EffectiveTier());
    const uint64_t initial_want = want_inout;
    uint32_t flat_halvings = 0u;
    while (true) {
        try {
            AqeOverflowRetryConfig cfg;
            cfg.stage_id = (ctx.plan != nullptr) ? ctx.plan->pipeline_stage_id : 0u;
            cfg.device_id = ctx.device_id;
            const uint64_t rg_ceil =
                (SaturatingAddU64(want_inout, kAqeRowGroupRows - 1ULL) / kAqeRowGroupRows) * kAqeRowGroupRows;
            cfg.initial_morsel_rows = std::max<uint64_t>(kAqeRowGroupRows, rg_ceil);
            cfg.min_morsel_rows = kAqeRowGroupRows;
            cfg.max_retries = kAqeMaxOverflowRetries;
            cfg.stage_label = (stage_label != nullptr) ? stage_label : "fused_stage_chunk";
            aqe_driver.ExecuteWithOverflowRetry(
                cfg,
                [&](uint64_t aqe_rows, uint32_t /*attempt*/) {
                    uint64_t eff = std::min<uint64_t>(want_inout, aqe_rows);
                    if (aqe_rows < want_inout && align_rows > 1ULL && eff > align_rows) {
                        eff = (eff / align_rows) * align_rows;
                    }
                    if (eff == 0ULL) eff = want_inout;
                    want_inout = eff;
                    attempt_fn(want_inout);
                },
                std::function<void()>());
            if (flat_halvings > 0u && want_inout < initial_want) {
                EmitFusedAqeTrigger(ctx.state.profiler, cfg.stage_id, "FlatVarcharOverflow",
                                    "StandardChunk", "HalvedVarcharChunk", initial_want, want_inout,
                                    cfg.stage_label + " halved chunk rows from " +
                                        std::to_string(initial_want) + " to " + std::to_string(want_inout));
            }
            return;
        } catch (const FlatVarcharOverflowException &) {
            if (want_inout <= min_chunk_rows) throw;
            uint64_t halved = want_inout / 2ULL;
            if (align_rows > 1ULL) halved = (halved / align_rows) * align_rows;
            want_inout = std::max<uint64_t>(min_chunk_rows, halved);
            adaptive_chunk_inout = want_inout;
            ++flat_halvings;
        }
    }
}

template <typename ChunkFn>
inline void StreamChunkedRowsWithOverflowRetry(const FusedStageExecContext &ctx,
                                               uint64_t total_rows, uint64_t init_chunk_rows,
                                               uint64_t min_chunk_rows, uint64_t align_rows,
                                               const char *stage_label, ChunkFn chunk_fn) {
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(init_chunk_rows, total_rows);
    while (pos < total_rows) {
        CheckQueryCancelled(ctx.state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, total_rows - pos);
        if (align_rows > 1ULL && pos + want < total_rows) {
            want = (want / align_rows) * align_rows;
            if (want < min_chunk_rows) want = std::min<uint64_t>(min_chunk_rows, total_rows - pos);
        }
        ExecuteChunkedWithAqeOverflowRetry(
            ctx, want, adaptive_chunk, min_chunk_rows, align_rows, stage_label,
            [&](uint64_t &cur_n) { chunk_fn(pos, cur_n); });
        pos += want;
        adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
    }
}

struct ExprProgBuilder {
    TenzzaExprProgramDesc prog;

    ExprProgBuilder(uint8_t num_inputs, TenzzaDType out_dtype, uint32_t flags = 0u) {
        std::memset(&prog, 0, sizeof(prog));
        prog.num_inputs = num_inputs;
        prog.output_dtype = static_cast<uint8_t>(out_dtype);
        prog.flags = flags;
    }

    uint8_t Emit(uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t rtype,
                 uint8_t flags = 0u, uint8_t aux_u8 = 0u, int64_t imm_i64 = 0LL,
                 uint64_t imm_u64 = 0ULL) {
        TenzzaExprInstr &ins = prog.instructions[prog.num_instructions++];
        ins.opcode = op; ins.dst_reg = dst; ins.src0_reg = s0; ins.src1_reg = s1; ins.src2_reg = s2;
        ins.result_type = rtype; ins.flags = flags; ins.aux_u8 = aux_u8;
        ins.imm_i64 = imm_i64; ins.imm_u64 = imm_u64;
        if (static_cast<uint8_t>(dst + 1u) > prog.max_live_regs) prog.max_live_regs = static_cast<uint8_t>(dst + 1u);
        prog.output_reg = dst;
        return dst;
    }

    uint8_t Col(uint8_t dst, uint8_t in_idx, uint8_t rtype) { return Emit(TENZZA_EOP_COLUMN, dst, in_idx, 0u, 0u, rtype); }
    uint8_t ConstI64(uint8_t dst, uint8_t rtype, int64_t v, uint8_t flags = 0u) {
        return Emit(TENZZA_EOP_CONSTANT, dst, 0u, 0u, 0u, rtype, flags, 0u, v, 0ULL);
    }
    uint8_t ConstF64(uint8_t dst, double v) {
        int64_t bits = 0LL; std::memcpy(&bits, &v, sizeof(bits));
        return Emit(TENZZA_EOP_CONSTANT, dst, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, bits, 0ULL);
    }
};

struct ScopedRawViewGuard {
    TenzzaColumnView view;
    int32_t device_id;

    explicit ScopedRawViewGuard(int32_t dev_id) : device_id(dev_id) { std::memset(&view, 0, sizeof(view)); }
    ~ScopedRawViewGuard() {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.device_free == nullptr) return;
        void *ptrs[4] = {view.d_data, view.d_offs, view.d_lens, view.d_valid_bits};
        for (int i = 0; i < 4; ++i) {
            if (ptrs[i] == nullptr) continue;
            bool dup = false;
            for (int j = 0; j < i; ++j) dup = dup || (ptrs[j] == ptrs[i]);
            if (!dup) (void)papi.device_free(ptrs[i], device_id);
        }
        view.d_data = nullptr; view.d_offs = nullptr; view.d_lens = nullptr; view.d_valid_bits = nullptr;
    }

private:
    ScopedRawViewGuard(const ScopedRawViewGuard &);
    ScopedRawViewGuard &operator=(const ScopedRawViewGuard &);
};

inline DeviceColumn AdoptRawViewToOwnedColumnOnGpu(ScopedRawViewGuard &raw_guard,
                                                   const LogicalType &out_ltype,
                                                   TenzzaDType out_dtype, int32_t device_id) {
    TenzzaColumnView &rv = raw_guard.view;
    const uint64_t rows = rv.row_count;
    if (rows == 0ULL) return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, device_id);
    DeviceColumn dst;
    dst.logical_type = out_ltype; dst.dtype = out_dtype; dst.row_count = rows;
    dst.byte_count = (out_dtype == TENZZA_DTYPE_VARCHAR) ? rv.byte_count : 0ULL;
    dst.has_nulls = (rv.has_nulls != 0u && rv.d_valid_bits != nullptr);
    dst.device_id = device_id; dst.storage_kind = TENZZA_STORAGE_FLAT;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (rv.d_valid_bits != nullptr) {
        if (dst.has_nulls) {
            dst.valid_bits = DeviceBuffer::Adopt(rv.d_valid_bits, BitmaskWordCount(rows) * sizeof(uint64_t), device_id);
            rv.d_valid_bits = nullptr;
        } else {
            uint64_t *pv = rv.d_valid_bits; rv.d_valid_bits = nullptr;
            if (papi.device_free != nullptr) (void)papi.device_free(pv, device_id);
        }
    }
    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        const uint64_t db = (rv.byte_count > 0ULL) ? rv.byte_count : 16ULL;
        if (rv.d_data != nullptr) { dst.data = DeviceBuffer::Adopt(rv.d_data, db, device_id); rv.d_data = nullptr; }
        if (rv.d_offs != nullptr) { dst.offsets = DeviceBuffer::Adopt(rv.d_offs, (rows + 1ULL) * sizeof(uint32_t), device_id); rv.d_offs = nullptr; }
        if (rv.d_lens != nullptr) { dst.lengths = DeviceBuffer::Adopt(rv.d_lens, rows * sizeof(uint32_t), device_id); rv.d_lens = nullptr; }
        if (dst.data.Empty()) dst.data.Allocate(16ULL, device_id);
        if (dst.lengths.Empty()) EnsureVarcharLengthsOnGpu(dst, device_id);
    } else {
        const uint64_t eb = DTypeElementBytes(out_dtype);
        if (rv.d_data != nullptr) { dst.data = DeviceBuffer::Adopt(rv.d_data, rows * eb, device_id); rv.d_data = nullptr; }
        if (rv.d_offs != nullptr) { uint32_t *po = rv.d_offs; rv.d_offs = nullptr; if (papi.device_free != nullptr) (void)papi.device_free(po, device_id); }
        if (rv.d_lens != nullptr) { uint32_t *pl = rv.d_lens; rv.d_lens = nullptr; if (papi.device_free != nullptr) (void)papi.device_free(pl, device_id); }
        if (dst.data.Empty()) dst.data.Allocate(rows * eb, device_id);
    }
    return dst;
}

inline bool ExprHasRuntimeRef(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_AGGREGATE || cls == ExpressionClass::BOUND_WINDOW ||
        cls == ExpressionClass::BOUND_UNNEST) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) { if (!found && ExprHasRuntimeRef(child)) found = true; });
    return found;
}

inline bool EvalConstScalarOpt(ClientContext *client_opt, const Expression &expr, Value &val_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        val_out = expr.Cast<BoundConstantExpression>().value;
        return true;
    }
    if (client_opt == nullptr || !expr.IsFoldable() || !expr.IsScalar() || expr.IsVolatile() ||
        expr.HasParameter() || expr.HasSubquery() || ExprHasRuntimeRef(expr) ||
        ExprContainsErrorFunction(expr)) return false;
    return ExpressionExecutor::TryEvaluateScalar(*client_opt, expr, val_out);
}

inline bool ExtractConstVarcharOpt(ClientContext *client_opt, const Expression &expr,
                                   bool &is_null, std::string &out_str) {
    if (expr_lower_detail::TryExtractConstVarchar(expr, is_null, out_str)) return true;
    Value v;
    if (!EvalConstScalarOpt(client_opt, expr, v)) return false;
    if (v.IsNull()) { is_null = true; out_str.clear(); return true; }
    if (v.type().id() != LogicalTypeId::VARCHAR) return false;
    is_null = false; out_str = StringValue::Get(v);
    return true;
}

inline bool ExtractConstInt64Opt(ClientContext *client_opt, const Expression &expr,
                                 bool &is_null, int64_t &out_val) {
    if (expr_lower_detail::IsNullConstExpr(expr)) { is_null = true; out_val = 0LL; return true; }
    is_null = false;
    if (expr_lower_detail::TryExtractConstInt64(expr, out_val)) return true;
    Value v;
    if (!EvalConstScalarOpt(client_opt, expr, v)) return false;
    if (v.IsNull()) { is_null = true; out_val = 0LL; return true; }
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:  out_val = static_cast<int64_t>(TinyIntValue::Get(v));  return true;
    case LogicalTypeId::SMALLINT: out_val = static_cast<int64_t>(SmallIntValue::Get(v)); return true;
    case LogicalTypeId::INTEGER:  out_val = static_cast<int64_t>(IntegerValue::Get(v));  return true;
    case LogicalTypeId::BIGINT:   out_val = BigIntValue::Get(v);                         return true;
    case LogicalTypeId::UTINYINT: out_val = static_cast<int64_t>(UTinyIntValue::Get(v)); return true;
    case LogicalTypeId::USMALLINT: out_val = static_cast<int64_t>(USmallIntValue::Get(v)); return true;
    case LogicalTypeId::UINTEGER: out_val = static_cast<int64_t>(UIntegerValue::Get(v)); return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out_val = static_cast<int64_t>(u);
        return true;
    }
    default: return false;
    }
}

inline bool TryEvalConstScalarOpt(ClientContext *c, const Expression &e, Value &v) { return EvalConstScalarOpt(c, e, v); } // ZT-TEMP-ALIAS
inline bool TryExtractConstVarcharOpt(ClientContext *c, const Expression &e, bool &n, std::string &o) { return ExtractConstVarcharOpt(c, e, n, o); } // ZT-TEMP-ALIAS
inline bool TryExtractConstInt64Opt(ClientContext *c, const Expression &e, bool &n, int64_t &o) { return ExtractConstInt64Opt(c, e, n, o); } // ZT-TEMP-ALIAS

inline bool ResolveBoundColSlot(const DeviceTable &tbl, const Expression &expr, size_t &slot_out) {
    idx_t ci = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || !tbl.FindColumnByBinding(cr.binding, ci)) return false;
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        ci = expr.Cast<BoundReferenceExpression>().index;
    } else return false;
    if (ci >= tbl.columns.size()) return false;
    slot_out = static_cast<size_t>(ci);
    return true;
}

inline bool ResolveDirectStoreRefVarcharCol(const DeviceTable &tbl, const Expression &expr,
                                            size_t &slot_out) {
    size_t ci = 0u;
    if (!ResolveBoundColSlot(tbl, expr, ci)) return false;
    const DeviceColumn &col = tbl.columns[ci];
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef()) return false;
    slot_out = ci;
    return true;
}

inline void CollectExprColRefs(const DeviceTable &tbl, const Expression &expr,
                               std::vector<uint8_t> &used, bool *all_resolved_opt = nullptr) {
    if (all_resolved_opt != nullptr && !(*all_resolved_opt)) return;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t ci = 0u;
        if (ResolveBoundColSlot(tbl, expr, ci) && ci < used.size()) used[ci] = 1u;
        else if (all_resolved_opt != nullptr) *all_resolved_opt = false;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectExprColRefs(tbl, child, used, all_resolved_opt);
    });
}

inline bool ResolveActiveFilterRowIdsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                           DeviceBuffer &owned_ids, const uint32_t *&ids_ptr,
                                           uint64_t &surviving_out, const char *err_ctx) {
    ids_ptr = nullptr;
    surviving_out = input.row_count;
    if (!input.has_filter_bitmask || input.filter_bitmask.Empty() || input.row_count == 0ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (input.has_filter_surviving_count && input.filter_surviving_count == 0ULL) { surviving_out = 0ULL; return true; }
    if (input.device_id == state.device_id && input.has_filter_surviving_count &&
        !input.filter_surviving_row_ids.Empty() && input.filter_surviving_count <= input.row_count &&
        SaturatingMulU64(input.filter_surviving_count, sizeof(uint32_t)) <=
            input.filter_surviving_row_ids.SizeBytes()) {
        ids_ptr = input.filter_surviving_row_ids.As<uint32_t>();
        surviving_out = input.filter_surviving_count;
        return true;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasCorePrimitives() || papi.select_nonzero == nullptr) return false;
    const uint64_t cap = (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count)
                             ? std::max<uint64_t>(1ULL, input.filter_surviving_count)
                             : std::max<uint64_t>(1ULL, input.row_count);
    owned_ids.Allocate(cap * sizeof(uint32_t), state.device_id);
    uint64_t count = 0ULL;
    CheckPrimStatus(papi.select_nonzero(nullptr, input.filter_bitmask.As<uint64_t>(),
                                        input.row_count, owned_ids.As<uint32_t>(), &count, state.device_id),
                    err_ctx != nullptr ? err_ctx : "active filter row selection");
    state.RecordKernelLaunch(1ULL);
    ids_ptr = owned_ids.As<uint32_t>();
    surviving_out = count;
    return true;
}

inline DeviceTable GatherCompactTableSubset(const DeviceTable &src, const std::vector<uint8_t> &used_cols,
                                            const int32_t *d_row_ids, uint64_t out_rows,
                                            bool force_flat, int32_t device_id,
                                            ExecRuntimeState *state_opt = nullptr) {
    DeviceTable dst; dst.row_count = out_rows; dst.device_id = device_id; dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    for (size_t c = 0u; c < src.columns.size(); ++c) {
        const DeviceColumn &col = src.columns[c];
        if (c < used_cols.size() && used_cols[c] != 0u) {
            DeviceColumn g = GatherColumn(col, d_row_ids, out_rows, false, device_id);
            if (state_opt != nullptr) state_opt->RecordKernelLaunch(1ULL);
            if (force_flat && g.IsIndexedStoreRef()) EnsureFlatOnGpu(g, device_id);
            dst.columns.push_back(std::move(g));
        } else {
            dst.columns.push_back(AllocateDeviceColumn(col.logical_type, col.dtype, 0ULL, 0ULL, false, device_id));
        }
    }
    return dst;
}

inline DeviceTable GatherTablePreservePruned(const DeviceTable &src, const int32_t *d_row_ids,
                                             uint64_t out_rows, bool allow_null_sentinel,
                                             int32_t device_id) {
    DeviceTable dst; dst.row_count = out_rows; dst.device_id = device_id; dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    for (size_t c = 0u; c < src.columns.size(); ++c) {
        const DeviceColumn &col = src.columns[c];
        if (src.row_count > 0ULL && col.row_count == 0ULL) {
            dst.columns.push_back(AllocateDeviceColumn(col.logical_type, col.dtype, 0ULL, 0ULL, false, device_id));
        } else {
            dst.columns.push_back(GatherColumn(col, d_row_ids, out_rows, allow_null_sentinel, device_id));
        }
    }
    return dst;
}

inline DeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types,
                                            const vector<ColumnBinding> &bindings,
                                            int32_t device_id) {
    DeviceTable out; out.row_count = 0ULL; out.device_id = device_id; out.bindings = bindings;
    out.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) dt = TENZZA_DTYPE_I64;
        out.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return out;
}

template <typename InvokeFn>
inline int32_t RunStringOpWithResizeLoop(ExecRuntimeState &state, const DeviceColumn &eff_src,
                                         bool is_compressed_src, const LogicalType &out_ltype,
                                         TenzzaDType out_dtype, uint64_t initial_varchar_cap,
                                         const char *err_ctx, InvokeFn invoke_fn,
                                         DeviceColumn &out_col) {
    uint64_t varchar_cap = initial_varchar_cap;
    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(out_ltype, out_dtype, eff_src.row_count,
                                                varchar_cap, true, state.device_id);
        const TenzzaColumnView src_view = eff_src.MakeView();
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const int32_t rc = invoke_fn(src_view, dst_view);
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return rc;
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL && out_dtype == TENZZA_DTYPE_VARCHAR) {
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw FlatVarcharOverflowException(
                    std::string("NATIVE_PLAN_UNAVAILABLE: ") +
                    (err_ctx != nullptr ? err_ctx : "string_eval") +
                    ": materialized flat VARCHAR output exceeds 32-bit offset limit");
            }
            if (attempt < 3) {
                uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, SaturatingMulU64(varchar_cap, 2ULL));
                if (next_cap > kMaxFlatVarcharCap && dst_view.byte_count <= kMaxFlatVarcharCap) {
                    next_cap = (dst_view.byte_count > varchar_cap) ? dst_view.byte_count : kMaxFlatVarcharCap;
                }
                if (next_cap > varchar_cap) { varchar_cap = next_cap; continue; }
            }
        }
        if (rc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(rc, err_ctx != nullptr ? err_ctx : "string_op");
        dst.row_count = dst_view.row_count; dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (dst.dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_flat",
                            is_compressed_src ? "filtered_string_contains_count" : "string_flat");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return TENZZA_STRING_OK;
    }
    return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
}

} // namespace fused_stage_op

// First-class cross-operator GPU fusion stage (`E5 JIT` / fused AOT / E4 / E3 + chunked retry).
class FusedStageOp {
public:
    explicit FusedStageOp(ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr)
        : ctx_(state, plan_opt) {}

    static FusedStageDescriptor Describe(const ExecNode &node) {
        FusedStageDescriptor d;
        d.expr_tier = node.phys_plan.expr_tier; d.fallback_expr_tier = node.phys_plan.fallback_expr_tier;
        d.aot_template = node.phys_plan.aot_template; d.aot_gate_class = node.phys_plan.aot_gate_class;
        d.data_feature_trust = node.phys_plan.data_feature_trust; d.string_strategy = node.phys_plan.string_strategy;
        d.fusion_boundary = node.phys_plan.fusion_boundary; d.supports_aqe = false;
        return d;
    }
    const fused_stage_op::FusedStageExecContext &Context() const { return ctx_; }
    ExecutionTier EffectiveTier() const { return ctx_.EffectiveTier(); }
    fused_stage_op::RuntimeExprDispatchPlan ResolveDispatch(
        const TenzzaExprProgramDesc &prog, bool wide, bool dec_f64, bool e5_ok,
        bool tiny_ok = true, uint64_t rows = 0ULL, TenzzaExprVariantHint hint = TENZZA_EXPR_VARIANT_AUTO) const {
        return fused_stage_op::ResolveRuntimeExprDispatchPlan(ctx_, prog, wide, dec_f64, e5_ok, tiny_ok, rows, hint);
    }
    fused_stage_op::CompiledExprStageResult Execute(
        const fused_stage_op::RuntimeExprDispatchPlan &dispatch, const StringExprEngineApiTable &api,
        const TenzzaExprProgramDesc &prog, const std::vector<const DeviceColumn *> &compact_inputs,
        std::vector<TenzzaColumnView> &in_views, bool any_fixed_store_ref, DeviceColumn &dst,
        TenzzaColumnView &dst_view, const fused_stage_op::AotStageExecParams *aot_params = nullptr) const {
        return fused_stage_op::ExecuteCompiledExprStage(
            ctx_, dispatch, api, prog, compact_inputs, in_views, any_fixed_store_ref, dst, dst_view, aot_params);
    }
    fused_stage_op::StringExecPolicy ResolveStringPolicy() const { return fused_stage_op::ResolveStringExecPolicy(ctx_); }
    template <typename ChunkFn>
    void ExecuteChunked(uint64_t total_rows, uint64_t init_chunk_rows, uint64_t min_chunk_rows,
                        uint64_t align_rows, const char *stage_label, ChunkFn chunk_fn) const {
        fused_stage_op::StreamChunkedRowsWithOverflowRetry(
            ctx_, total_rows, init_chunk_rows, min_chunk_rows, align_rows, stage_label, chunk_fn);
    }

private:
    fused_stage_op::FusedStageExecContext ctx_;
};

} // namespace tenzza
} // namespace duckdb
