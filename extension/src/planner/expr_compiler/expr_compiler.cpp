// SPDX-License-Identifier: Apache-2.0
// Compile-time AST expression compiler consuming `PhysicalNodePlan` tiers & AOT
// template IDs and wrapping `ExprProgramLowerer`.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.

#include "planner/expr_compiler/expr_compiler.hpp"

#include "plan/func_alias_canonical.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstring>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

uint64_t HashProgramDescFnv1a(uint64_t seed, const TenzzaExprProgramDesc &prog) {
    uint64_t h = (seed == 0ULL) ? 14695981039346656037ULL : seed;
    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&prog);
    const size_t header_len =
        static_cast<size_t>(reinterpret_cast<const uint8_t *>(prog.instructions) - bytes);
    for (size_t i = 0u; i < header_len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    const size_t n_inst = (prog.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS)
                              ? static_cast<size_t>(prog.num_instructions)
                              : static_cast<size_t>(TENZZA_EXPR_MAX_INSTRUCTIONS);
    const uint8_t *ibytes = reinterpret_cast<const uint8_t *>(prog.instructions);
    const size_t ilen = n_inst * sizeof(TenzzaExprInstr);
    for (size_t i = 0u; i < ilen; ++i) {
        h ^= static_cast<uint64_t>(ibytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool IsTinyAluFamilyTemplate(AotTemplateId id) {
    return id == AotTemplateId::TinyAlu || id == AotTemplateId::SortTinyAluTopN ||
           id == AotTemplateId::AggTinyAlu;
}

AotTemplateId ResolveEffectiveAotTemplate(const PhysicalNodePlan &phys_plan,
                                          const LoweredExprProgram &lowered) {
    if (phys_plan.aot_template != AotTemplateId::None) {
        return phys_plan.aot_template;
    }
    if (lowered.matches_aot_template && lowered.aot_template_id >= 0) {
        switch (lowered.aot_template_id) {
        case TENZZA_AOT_CONDITIONAL_AFFINE_SUM:
            return AotTemplateId::CondAffineSum;
        case TENZZA_AOT_TEMPORAL_EXTRACT_YEAR:
            return AotTemplateId::ExtractYear;
        case TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN:
            return AotTemplateId::DateTruncMin;
        case TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE:
            return AotTemplateId::DecimalDiscountRevenue;
        default:
            break;
        }
    }
    if (lowered.is_pure_affine) {
        return AotTemplateId::LinearSumLift;
    }
    return AotTemplateId::TinyAlu;
}

void ApplyTierExprFlag(TenzzaExprProgramDesc &program, bool disable_spec_flag) {
    if (disable_spec_flag) {
        program.flags |= TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS;
    } else {
        program.flags &= ~static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS);
    }
}

TenzzaExprVariantHint ClampRecommendedVariant(const LoweredExprProgram &lowered,
                                              bool disable_spec_flag) {
    if (disable_spec_flag) {
        return (lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS || lowered.uses_int128 ||
                lowered.produces_varchar)
                   ? TENZZA_EXPR_VARIANT_E4_MICROTILE
                   : TENZZA_EXPR_VARIANT_E3_BYTECODE_VM;
    }
    return lowered.recommended_expr_variant;
}

void PopulateAotPlan(const PhysicalNodePlan &phys_plan,
                     const LoweredExprProgram &lowered,
                     AotExprPlan &aot_out) {
    aot_out = AotExprPlan();
    aot_out.active = true;
    aot_out.template_id = ResolveEffectiveAotTemplate(phys_plan, lowered);
    aot_out.uses_tiny_alu_c_abi = IsTinyAluFamilyTemplate(aot_out.template_id);
    aot_out.primary_program = lowered.program;
    aot_out.fallback_program = lowered;

    TenzzaExprAotTemplate e2_tpl = TENZZA_AOT_CONDITIONAL_AFFINE_SUM;
    if (ExprCompiler::MapAotTemplateToE2CAbi(aot_out.template_id, e2_tpl)) {
        aot_out.has_e2_c_abi_template = true;
        aot_out.e2_c_abi_template = e2_tpl;
    }

    TenzzaExprLiftKind e1_lift = TENZZA_LIFT_LINEAR_SUM;
    if (ExprCompiler::MapAotTemplateToE1Lift(aot_out.template_id, e1_lift)) {
        aot_out.has_e1_lift_spec = true;
        std::memset(&aot_out.e1_lift_spec, 0, sizeof(aot_out.e1_lift_spec));
        aot_out.e1_lift_spec.lift_kind = static_cast<int32_t>(e1_lift);
        aot_out.e1_lift_spec.coeff_a = 1.0;
    }
}

void FinalizeCompiledPlan(LoweredExprProgram &&lowered,
                          const PhysicalNodePlan &phys_plan,
                          bool is_filter_site,
                          CompiledExprPlan &out) {
    out.fallback_tier = phys_plan.fallback_expr_tier;
    if (!lowered.ok) {
        out.ok = false;
        out.fail_code = lowered.fail_code;
        out.error = lowered.error;
        return;
    }

    const bool disable_spec_flag =
        phys_plan.set_disable_spec_expr_flag ||
        (phys_plan.execution_tier == ExecutionTier::Tier1Base);
    out.spec_disabled_flag_set = disable_spec_flag;
    ApplyTierExprFlag(lowered.program, disable_spec_flag);

    // ALWAYS populate E3 bytecode plan (guaranteed fallback for Metal / Tier1Base / unsupported).
    out.e3_program.valid = true;
    out.e3_program.lowered = lowered;
    out.e3_program.recommended_variant = ClampRecommendedVariant(lowered, disable_spec_flag);

    if (disable_spec_flag || phys_plan.expr_tier == ExprExecTier::E3BytecodeVM) {
        out.active_tier = ExprExecTier::E3BytecodeVM;
        out.ok = true;
        out.fail_code = static_cast<int32_t>(TENZZA_EXPR_OK);
        return;
    }

    if (phys_plan.expr_tier == ExprExecTier::AotCompiled) {
        out.active_tier = ExprExecTier::AotCompiled;
        PopulateAotPlan(phys_plan, lowered, out.aot_plan);
        out.ok = true;
        out.fail_code = static_cast<int32_t>(TENZZA_EXPR_OK);
        return;
    }

    if (phys_plan.expr_tier == ExprExecTier::E5WholeStageJit) {
        out.active_tier = ExprExecTier::E5WholeStageJit;
        out.e5_jit_spec.active = true;
        out.e5_jit_spec.fusion_kind = phys_plan.fusion_kind;
        out.e5_jit_spec.sip_bloom_eligible = phys_plan.use_sip_bloom;
        if (is_filter_site) {
            out.e5_jit_spec.has_filter_program = true;
            out.e5_jit_spec.filter_program = lowered.program;
        } else {
            out.e5_jit_spec.key_programs.push_back(lowered.program);
        }
        out.e5_jit_spec.ir_fingerprint = HashProgramDescFnv1a(0ULL, lowered.program);
        out.ok = true;
        out.fail_code = static_cast<int32_t>(TENZZA_EXPR_OK);
        return;
    }

    out.active_tier = ExprExecTier::E3BytecodeVM;
    out.ok = true;
    out.fail_code = static_cast<int32_t>(TENZZA_EXPR_OK);
}

} // namespace

bool ExprCompiler::MapAotTemplateToE2CAbi(AotTemplateId id, TenzzaExprAotTemplate &out_c_abi) {
    switch (id) {
    case AotTemplateId::CondAffineSum:
        out_c_abi = TENZZA_AOT_CONDITIONAL_AFFINE_SUM;
        return true;
    case AotTemplateId::ExtractYear:
        out_c_abi = TENZZA_AOT_TEMPORAL_EXTRACT_YEAR;
        return true;
    case AotTemplateId::DateTruncMin:
        out_c_abi = TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN;
        return true;
    case AotTemplateId::DecimalDiscountRevenue:
        out_c_abi = TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE;
        return true;
    default:
        return false;
    }
}

bool ExprCompiler::MapAotTemplateToE1Lift(AotTemplateId id, TenzzaExprLiftKind &out_lift) {
    switch (id) {
    case AotTemplateId::LinearSumLift:
        out_lift = TENZZA_LIFT_LINEAR_SUM;
        return true;
    case AotTemplateId::RleEvalLift:
        out_lift = TENZZA_LIFT_RLE_EVAL;
        return true;
    case AotTemplateId::DictDomainLift:
    case AotTemplateId::StringDictLift:
        out_lift = TENZZA_LIFT_DICT_DOMAIN;
        return true;
    default:
        return false;
    }
}

CompiledExprPlan ExprCompiler::CompileExpression(const Expression &expr,
                                                 const PhysicalNodePlan &phys_plan,
                                                 const ExprLoweringOptions &opts) {
    CompiledExprPlan out;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    const bool is_filter_site = (opts.site == ExprLoweringSite::WHERE_FILTER ||
                                 opts.site == ExprLoweringSite::HAVING_FILTER ||
                                 opts.site == ExprLoweringSite::JOIN_RESIDUAL ||
                                 opts.site == ExprLoweringSite::AGG_FILTER);
    FinalizeCompiledPlan(std::move(lowered), phys_plan, is_filter_site, out);
    if (phys_plan.expr_plan && phys_plan.expr_plan->compiled) {
        out.physical_expr_plan = phys_plan.expr_plan;
        if (const CompiledExprNode *existing = FindCompiledExpr(*phys_plan.expr_plan, &expr)) {
            out.compiled_expr_node = std::make_shared<CompiledExprNode>(*existing);
        }
    }
    if (!out.compiled_expr_node) {
        out.compiled_expr_node = CompilePhysicalExprNode(expr);
    }
    return out;
}

CompiledExprPlan ExprCompiler::CompileConjunction(
    const vector<unique_ptr<Expression>> &predicates,
    const PhysicalNodePlan &phys_plan,
    const ExprLoweringOptions &opts) {
    CompiledExprPlan out;
    ExprLoweringOptions eff_opts = opts;
    if (eff_opts.site == ExprLoweringSite::PROJECTION) {
        eff_opts.site = ExprLoweringSite::WHERE_FILTER;
    }
    LoweredExprProgram lowered = ExprProgramLowerer::LowerConjunction(predicates, eff_opts);
    FinalizeCompiledPlan(std::move(lowered), phys_plan, true, out);
    return out;
}

CompiledExprPlan ExprCompiler::CompileNodeExpressions(const ExecNode &node,
                                                      const ExprLoweringOptions &opts) {
    CompiledExprPlan out;
    const PhysicalNodePlan &pp = node.phys_plan;
    out.fallback_tier = pp.fallback_expr_tier;
    if (pp.expr_plan && pp.expr_plan->compiled) {
        out.physical_expr_plan = pp.expr_plan;
    }

    if (node.kind == ExecNodeKind::FILTER) {
        ExprLoweringOptions fopts = opts;
        fopts.site = ExprLoweringSite::WHERE_FILTER;
        return CompileConjunction(node.expressions, pp, fopts);
    }

    if (node.kind == ExecNodeKind::PROJECTION) {
        if (node.expressions.empty() || !node.expressions[0]) {
            out.ok = false;
            out.fail_code = static_cast<int32_t>(TENZZA_EXPR_ERR_INVALID_ARG);
            out.error = "Projection ExecNode has no expressions to compile";
            return out;
        }
        ExprLoweringOptions popts = opts;
        popts.site = ExprLoweringSite::PROJECTION;
        CompiledExprPlan primary = CompileExpression(*node.expressions[0], pp, popts);
        if (!primary.ok) {
            return primary;
        }
        for (size_t i = 1u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            LoweredExprProgram extra =
                ExprProgramLowerer::LowerExpression(*node.expressions[i], popts);
            if (!extra.ok) {
                primary.ok = false;
                primary.fail_code = extra.fail_code;
                primary.error = extra.error;
                primary.e5_jit_spec.active = false;
                primary.e5_jit_spec.key_programs.clear();
                primary.aot_plan.active = false;
                return primary;
            }
            ApplyTierExprFlag(extra.program, primary.spec_disabled_flag_set);
            if (primary.e5_jit_spec.active) {
                primary.e5_jit_spec.key_programs.push_back(extra.program);
                primary.e5_jit_spec.ir_fingerprint =
                    HashProgramDescFnv1a(primary.e5_jit_spec.ir_fingerprint, extra.program);
            }
        }
        return primary;
    }

    if (node.kind == ExecNodeKind::AGGREGATE) {
        const bool disable_spec_flag =
            pp.set_disable_spec_expr_flag || (pp.execution_tier == ExecutionTier::Tier1Base);
        out.spec_disabled_flag_set = disable_spec_flag;
        uint64_t fp = 0ULL;
        bool has_first_key = false;
        LoweredExprProgram first_key_prog;
        bool has_first_agg = false;
        LoweredExprProgram first_agg_prog;

        ExprLoweringOptions key_opts = opts;
        key_opts.site = ExprLoweringSite::GROUP_BY_KEY;
        key_opts.is_aggregate_sum_input = false;
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (!node.groups[g]) {
                continue;
            }
            LoweredExprProgram kp = ExprProgramLowerer::LowerExpression(*node.groups[g], key_opts);
            if (!kp.ok) {
                out.ok = false;
                out.fail_code = kp.fail_code;
                out.error = kp.error;
                return out;
            }
            ApplyTierExprFlag(kp.program, disable_spec_flag);
            if (!has_first_key) {
                first_key_prog = kp;
                has_first_key = true;
            }
            out.e5_jit_spec.key_programs.push_back(kp.program);
            fp = HashProgramDescFnv1a(fp, kp.program);
        }

        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            if (!node.expressions[a] ||
                node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                continue;
            }
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            if (ba.children.empty() || !ba.children[0]) {
                continue;
            }
            const std::string cname = CanonicalFuncName(ba);
            ExprLoweringOptions agg_opts = opts;
            agg_opts.site = ExprLoweringSite::AGG_INPUT;
            agg_opts.is_aggregate_sum_input = (cname == "sum" || cname == "sum_no_overflow");

            LoweredExprProgram ap =
                ExprProgramLowerer::LowerExpression(*ba.children[0], agg_opts);
            if (!ap.ok) {
                out.ok = false;
                out.fail_code = ap.fail_code;
                out.error = ap.error;
                return out;
            }
            ApplyTierExprFlag(ap.program, disable_spec_flag);
            if (!has_first_agg) {
                first_agg_prog = ap;
                has_first_agg = true;
            }
            out.e5_jit_spec.agg_input_programs.push_back(ap.program);
            fp = HashProgramDescFnv1a(fp, ap.program);
        }

        if (!has_first_agg && !has_first_key) {
            out.ok = true;
            out.active_tier = ExprExecTier::E3BytecodeVM;
            out.e5_jit_spec.key_programs.clear();
            out.e5_jit_spec.agg_input_programs.clear();
            return out;
        }

        // Prefer first aggregate input (`ap`) over group key (`kp`) for primary/AOT plan.
        const LoweredExprProgram &primary_prog = has_first_agg ? first_agg_prog : first_key_prog;
        out.e3_program.valid = true;
        out.e3_program.lowered = primary_prog;
        out.e3_program.recommended_variant =
            ClampRecommendedVariant(primary_prog, disable_spec_flag);

        if (disable_spec_flag || pp.expr_tier == ExprExecTier::E3BytecodeVM) {
            out.active_tier = ExprExecTier::E3BytecodeVM;
            out.e5_jit_spec.active = false;
            out.e5_jit_spec.key_programs.clear();
            out.e5_jit_spec.agg_input_programs.clear();
        } else if (pp.expr_tier == ExprExecTier::E5WholeStageJit) {
            out.active_tier = ExprExecTier::E5WholeStageJit;
            out.e5_jit_spec.active = true;
            out.e5_jit_spec.fusion_kind = pp.fusion_kind;
            out.e5_jit_spec.sip_bloom_eligible = pp.use_sip_bloom;
            out.e5_jit_spec.ir_fingerprint = fp;
        } else if (pp.expr_tier == ExprExecTier::AotCompiled) {
            out.active_tier = ExprExecTier::AotCompiled;
            PopulateAotPlan(pp, primary_prog, out.aot_plan);
            out.e5_jit_spec.active = false;
            out.e5_jit_spec.key_programs.clear();
            out.e5_jit_spec.agg_input_programs.clear();
        } else {
            out.active_tier = ExprExecTier::E3BytecodeVM;
            out.e5_jit_spec.active = false;
            out.e5_jit_spec.key_programs.clear();
            out.e5_jit_spec.agg_input_programs.clear();
        }

        out.ok = true;
        out.fail_code = static_cast<int32_t>(TENZZA_EXPR_OK);
        return out;
    }

    if ((node.kind == ExecNodeKind::ORDER_BY || node.kind == ExecNodeKind::TOP_N) &&
        !node.orders.empty() && node.orders[0].expression) {
        return CompileExpression(*node.orders[0].expression, pp, opts);
    }

    out.ok = true;
    out.active_tier = ExprExecTier::E3BytecodeVM;
    return out;
}

std::shared_ptr<CompiledExprNode> ExprCompiler::CompilePhysicalNode(const Expression &expr,
                                                                    std::string *error_out) {
    return CompilePhysicalExprNode(expr, error_out);
}

bool ExprCompiler::CompilePhysicalPlansForTree(ExecNode &root, std::string *error_out) {
    return CompilePhysicalExprPlansForTree(root, error_out);
}

} // namespace tenzza
} // namespace duckdb
