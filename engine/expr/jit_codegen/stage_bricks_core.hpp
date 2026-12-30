// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 composable core bricks for modular StageIR JIT codegen:
// KernelSections, BrickEmitContext, SourceBrick (ColLoadTable single-decode dedup),
// FilterBrick (SIP_BLOOM, IN_LIST bitset/scan 3VL, EXPR_PRED may_throw ordering),
// and ComputeBrick (lazy SSA ExprDAG emitter honoring exact narrow/wide widths).
#pragma once

#include "expr/jit_codegen/dialect_ops.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

inline constexpr uint32_t kStageSmemCompCap = 12u;

// Structured kernel code sections populated by composable bricks.
struct KernelSections {
    StagePreludeFlags prelude_flags;
    std::string decls;
    std::string extra_params;
    std::string block_setup;
    std::string tile_setup;
    std::string row_body;
    std::string block_finalize;
    // Optional override when a custom sink (Slice J3) manages its own tile loop structure.
    std::string custom_kernel_body;

    void AppendExtraParam(const std::string &param) {
        if (param.empty()) return;
        if (!extra_params.empty()) extra_params += ",\n    ";
        extra_params += param;
    }
};

struct StageSsaBitsetPlan {
    uint8_t lhs_reg = kStageNoReg;
    int32_t lhs_dtype = -1;
    bool negated = false;
    bool has_null = false;
    std::vector<uint16_t> const_slots;
};

struct StageConstDivPlan {
    bool is_128 = false;
    uint16_t const_slot = kStageNoSlot;
    int32_t rhs_dtype = -1;
    int shift = 0;
};

// Shared estimate of CompCache SMEM footprint (0 B phantom RLE when !need_rle).
uint32_t EstimateStageCompCacheSmemBytes(const StageCompEmitConfig &cfg) noexcept;

// Shared emission context tracking deduplicated column loads, emitted SSA registers,
// dialect flags, and structured kernel sections.
struct BrickEmitContext {
    const StageIR &ir;
    const DialectOps &dialect;
    std::vector<bool> col_loaded;
    std::vector<bool> reg_emitted;
    std::vector<int32_t> reg_dtype;
    std::vector<int32_t> reg_def_pc;
    std::vector<bool> reg_non_null;
    std::vector<bool> reg_explicit_non_null;
    std::vector<bool> reg_can_fail;
    std::vector<uint16_t> comp_slots;
    std::vector<bool> in_list_bitset_ready;
    std::vector<int32_t> ssa_bitset_idx;
    std::vector<StageSsaBitsetPlan> ssa_bitsets;
    std::vector<bool> ssa_bitset_hoisted;
    std::vector<int32_t> const_div_idx;
    std::vector<StageConstDivPlan> const_divs;
    std::vector<bool> const_div_hoisted;
    uint32_t num_comp_cols = 0u;
    uint32_t smem_comp_cols = 0u;
    uint32_t block_threads = 256u;
    bool use_comp_cache = false;
    bool in_row_do_loop = false;
    bool force_const_tile = false;
    KernelSections sections;
    StagePreludeFlags &flags;
    std::string entry_name;
    std::string row_var = "r";
    std::string error;

    BrickEmitContext(const StageIR &stage_ir, const DialectOps &dialect_ops);
};

// Emits deduplicated per-row column loads (at most one decode per canonical load_id).
// Supports FLAT, FIXED_COMP_REF (SMEM cache < 12, direct L1 >= 12), VARCHAR_DICT_REF /
// VARCHAR_DICT_TRANSIENT (u32 code), ROW_ID_ARANGE, and INDEXED_GATHER.
class SourceBrick {
public:
    static bool EmitColumnLoadIfNeeded(BrickEmitContext &ctx,
                                       uint16_t load_id,
                                       const std::string &indent,
                                       std::string &out);
};

// Emits filter clauses in exact StageIR.filters order (honoring may_throw barriers).
class FilterBrick {
public:
    // Emits once-per-CTA bitset precomputation for all use_bitset IN_LIST specs.
    static bool EmitBlockSetup(BrickEmitContext &ctx,
                               std::string &decls_out,
                               std::string &setup_out,
                               std::string &reg_load_out,
                               uint32_t *smem_bytes_out = nullptr);

    // Emits a single SIP_BLOOM check inside an active do { ... } while (false); row scope.
    static bool EmitSipBloom(BrickEmitContext &ctx,
                             const std::string &active_var,
                             const std::string &indent,
                             std::string &out);

    // Emits ir.filters[clause_idx] (SIP_BLOOM, IN_LIST, or EXPR_PRED) inside an active
    // do { ... } while (false); row scope (fail-closed if ctx.in_row_do_loop is false).
    static bool EmitFilterClause(BrickEmitContext &ctx,
                                 std::size_t clause_idx,
                                 const std::string &active_var,
                                 const std::string &indent,
                                 std::string &out);

    // Reusable wave32/wave64-portable SMEM active-lane refill helpers (LaneRefillSmem).
    static bool ShouldUseLaneRefill(const StageIR &ir) noexcept;
    static void EmitLaneRefillDecl(BrickEmitContext &ctx,
                                   std::string &decls_out,
                                   uint32_t *smem_bytes_out = nullptr);
    static void EmitLaneRefillPush(BrickEmitContext &ctx,
                                   const std::string &active_var,
                                   const std::string &row_off_expr,
                                   const std::string &count_var,
                                   const std::string &indent,
                                   std::string &out);
    static void EmitLaneRefillPop(BrickEmitContext &ctx,
                                  const std::string &take_expr,
                                  const std::string &indent,
                                  std::string &out);
};

// Emits SSA StageExprInstr nodes lazily, strictly honoring exact result_dtype bit widths.
class ComputeBrick {
public:
    static bool EmitExprInstr(BrickEmitContext &ctx,
                              std::size_t instr_idx,
                              const std::string &indent,
                              std::string &out);

    static bool EmitExprCone(BrickEmitContext &ctx,
                             uint8_t target_reg,
                             const std::string &indent,
                             std::string &out);
};

} // namespace tenzza::jit
