// SPDX-License-Identifier: Apache-2.0
// Compile-time AST expression compiler consuming `PhysicalNodePlan::{expr_tier,
// aot_template, fallback_expr_tier, set_disable_spec_expr_flag}` and wrapping
// `planner/expr_program_lowerer.hpp` to emit `AotExprPlan`, `E3BytecodeProgram`,
// and `E5JitIrSpec` with guaranteed E3 fallback parity.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// AOT compiled expression plan covering TinyAlu, SortTinyAluTopN, AggTinyAlu,
// StringDictLift, and preserved E1/E2 C ABI templates, always paired with a
// pre-lowered E3 bytecode fallback program for seamless Metal/unsupported fallback.
struct AotExprPlan {
    bool active;
    AotTemplateId template_id;
    bool uses_tiny_alu_c_abi;
    bool has_e2_c_abi_template;
    TenzzaExprAotTemplate e2_c_abi_template;
    bool has_e1_lift_spec;
    TenzzaExprLiftSpec e1_lift_spec;
    TenzzaExprProgramDesc primary_program;
    LoweredExprProgram fallback_program;

    AotExprPlan()
        : active(false),
          template_id(AotTemplateId::None),
          uses_tiny_alu_c_abi(false),
          has_e2_c_abi_template(false),
          e2_c_abi_template(TENZZA_AOT_CONDITIONAL_AFFINE_SUM),
          has_e1_lift_spec(false) {
        std::memset(&e1_lift_spec, 0, sizeof(e1_lift_spec));
        std::memset(&primary_program, 0, sizeof(primary_program));
    }
};

// E3/E4 bytecode program plan honoring `PhysicalNodePlan::set_disable_spec_expr_flag`
// via `TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS` (zero C ABI struct changes).
struct E3BytecodeProgram {
    bool valid;
    LoweredExprProgram lowered;
    TenzzaExprVariantHint recommended_variant;

    E3BytecodeProgram()
        : valid(false), recommended_variant(TENZZA_EXPR_VARIANT_E3_BYTECODE_VM) {}
};

// Whole-stage E5 JIT fused IR descriptor emitted when `expr_tier == E5WholeStageJit`.
struct E5JitIrSpec {
    bool active;
    FusionBoundaryPlanKind fusion_kind;
    bool has_filter_program;
    TenzzaExprProgramDesc filter_program;
    std::vector<TenzzaExprProgramDesc> key_programs;
    std::vector<TenzzaExprProgramDesc> agg_input_programs;
    bool sip_bloom_eligible;
    uint64_t ir_fingerprint;

    E5JitIrSpec()
        : active(false),
          fusion_kind(FusionBoundaryPlanKind::None),
          has_filter_program(false),
          sip_bloom_eligible(false),
          ir_fingerprint(0ULL) {
        std::memset(&filter_program, 0, sizeof(filter_program));
    }
};

// Unified compile-time expression lowering artifact produced by `ExprCompiler`.
struct CompiledExprPlan {
    bool ok;
    int32_t fail_code;
    std::string error;
    ExprExecTier active_tier;
    ExprExecTier fallback_tier;
    bool spec_disabled_flag_set;
    AotExprPlan aot_plan;
    E3BytecodeProgram e3_program;
    E5JitIrSpec e5_jit_spec;
    std::shared_ptr<CompiledExprNode> compiled_expr_node;
    std::shared_ptr<PhysicalExprPlan> physical_expr_plan;

    CompiledExprPlan()
        : ok(false),
          fail_code(0),
          active_tier(ExprExecTier::E3BytecodeVM),
          fallback_tier(ExprExecTier::E3BytecodeVM),
          spec_disabled_flag_set(false) {}
};

class ExprCompiler {
public:
    // Maps planner `AotTemplateId` to preserved E2 C ABI `TenzzaExprAotTemplate`.
    static bool MapAotTemplateToE2CAbi(AotTemplateId id, TenzzaExprAotTemplate &out_c_abi);

    // Maps planner `AotTemplateId` to preserved E1 C ABI `TenzzaExprLiftKind`.
    static bool MapAotTemplateToE1Lift(AotTemplateId id, TenzzaExprLiftKind &out_lift);

    // Compiles a single bound expression using the planner-selected `PhysicalNodePlan`.
    static CompiledExprPlan CompileExpression(
        const Expression &expr,
        const PhysicalNodePlan &phys_plan,
        const ExprLoweringOptions &opts = ExprLoweringOptions());

    // Compiles a conjunction of predicates (WHERE / HAVING / Join residual) using `phys_plan`.
    static CompiledExprPlan CompileConjunction(
        const vector<unique_ptr<Expression>> &predicates,
        const PhysicalNodePlan &phys_plan,
        const ExprLoweringOptions &opts = ExprLoweringOptions());

    // Compiles expressions attached to an `ExecNode` (filter, projection, agg keys/inputs,
    // or sort/top-n order keys) according to `node.phys_plan`.
    static CompiledExprPlan CompileNodeExpressions(
        const ExecNode &node,
        const ExprLoweringOptions &opts = ExprLoweringOptions());

    // Deterministic single-pass O(N) PhysicalExprPlan compilation delegators.
    static std::shared_ptr<CompiledExprNode> CompilePhysicalNode(
        const Expression &expr, std::string *error_out = nullptr);

    static bool CompilePhysicalPlansForTree(ExecNode &root, std::string *error_out = nullptr);
};

} // namespace tenzza
} // namespace duckdb
