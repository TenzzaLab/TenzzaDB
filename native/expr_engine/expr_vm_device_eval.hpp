// SPDX-License-Identifier: Apache-2.0
// Device-inline scalar E3 bytecode expression evaluator for zero-materialization
// fusion inside grouped/ungrouped aggregation (F1/F2) and sort-key evaluation.
// Supports the 64-bit fixed-width scalar subset of opcodes 1..85 (max 16 live
// virtual registers, zero VARCHAR/INT128/string-predicate allocations), keeping
// exact DuckDB 1.3.0 3-valued NULL and checked-overflow semantics.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "expr_engine/expr_bytecode_vm.hpp"
#include "expr_engine/expr_logical_cast.hpp"
#include "expr_engine/expr_row_errors.hpp"
#include "include/tqex_expr_engine_c_api.h"
#include "runtime/duckdb_semantics.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tqex_expr_inline {

constexpr uint32_t kInlineMaxRegs = tqex_expr::kExprE3MaxRegs;
constexpr uint32_t kInlineMaxInputs = tqex_expr::kExprMaxInputsInline;

// Lightweight device handle pointing to a staged TqexExprProgramDesc, its
// pre-analyzed ExprProgramMeta, and its resolved ExprDeviceCol array.
struct ExprInlineProgramRef {
    const TqexExprProgramDesc *d_prog = nullptr;
    const tqex_expr::ExprProgramMeta *d_meta = nullptr;
    const tqex_expr::ExprDeviceCol *d_inputs = nullptr;
    uint32_t num_inputs = 0u;
    uint8_t active = 0u;
    uint8_t output_dtype = 0u;
    uint8_t _pad[2]{};
};

// Host-side validator & metadata analyzer for the 64-bit fixed-width scalar
// inline E3 subset (opcodes 1..85; rejects INT128, VARCHAR, string preds,
// >16 live registers, >32 inputs, and non-binary collations so callers cleanly
// fall back to full E3/E4 materialization).
inline bool CanInlineEvalFixedProgram(const TqexExprProgramDesc *prog,
                                      const TqexTcrColumnView *inputs, uint32_t num_inputs,
                                      uint64_t row_count, tqex_expr::ExprProgramMeta &meta) {
    std::memset(&meta, 0, sizeof(meta));
    if (!prog) return false;
    if (prog->collation_is_non_binary != 0u) return false;
    if (prog->num_instructions == 0u || prog->num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS) {
        return false;
    }
    if (prog->max_live_regs > kInlineMaxRegs || prog->output_reg >= kInlineMaxRegs) {
        return false;
    }
    if ((prog->flags & (tqex_expr::kProgFlagUsesInt128 | tqex_expr::kProgFlagProducesVarchar)) !=
        0u) {
        return false;
    }
    if (!tqex_expr::IsValidDType(prog->output_dtype) ||
        prog->output_dtype == TQEX_TCR_VARCHAR || prog->output_dtype == TQEX_TCR_I128) {
        return false;
    }
    if (num_inputs > kInlineMaxInputs || prog->num_inputs > num_inputs) return false;
    if (num_inputs > 0u && !inputs) return false;

    for (uint32_t i = 0u; i < num_inputs; ++i) {
        const bool is_flat = (inputs[i].storage_kind == TQEX_TCR_STORAGE_FLAT);
        const bool is_fixed_ref = (inputs[i].storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF);
        if (!is_flat && !is_fixed_ref) return false;
        if (inputs[i].row_count != row_count) return false;
        if (!tqex_expr::IsValidDType(static_cast<uint8_t>(inputs[i].dtype))) return false;
        if (inputs[i].dtype == TQEX_TCR_VARCHAR || inputs[i].dtype == TQEX_TCR_I128) return false;
        if (row_count > 0ULL && is_flat && !inputs[i].data) return false;
    }

    uint8_t reg_dtype[kInlineMaxRegs]{};
    uint8_t reg_def[kInlineMaxRegs]{};
    auto has_reg = [&](uint8_t r) { return r < kInlineMaxRegs && reg_def[r] != 0u; };

    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const TqexExprInstr &ins = prog->instructions[pc];
        if (ins.dst_reg >= kInlineMaxRegs) return false;
        if (!tqex_expr::IsValidDType(ins.result_type)) return false;
        if (ins.result_type == TQEX_TCR_I128 || ins.result_type == TQEX_TCR_VARCHAR) return false;
        if (ins.dst_reg >= meta.max_reg_used) {
            meta.max_reg_used = static_cast<uint8_t>(ins.dst_reg + 1u);
        }

        switch (ins.opcode) {
        case TQEX_EOP_COLUMN: {
            const uint32_t eff = (prog->num_inputs > 0u) ? prog->num_inputs : num_inputs;
            if (ins.src0_reg >= eff || ins.src0_reg >= num_inputs ||
                inputs[ins.src0_reg].dtype != static_cast<int32_t>(ins.result_type)) {
                return false;
            }
            break;
        }
        case TQEX_EOP_CONSTANT:
            break;
        case TQEX_EOP_REFERENCE:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type) return false;
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_ADD:
        case TQEX_EOP_SUBTRACT:
        case TQEX_EOP_MULTIPLY:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_DIVIDE:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg)) return false;
            if (!tqex_expr::IsNumeric64DType(reg_dtype[ins.src0_reg]) ||
                !tqex_expr::IsNumeric64DType(reg_dtype[ins.src1_reg]) ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_INT_DIV:
        case TQEX_EOP_MOD:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type) {
                return false;
            }
            if (!tqex_expr::IsIntegerDType(ins.result_type) &&
                !(ins.opcode == TQEX_EOP_MOD && tqex_expr::IsFloatDType(ins.result_type))) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT:
        case TQEX_EOP_DECIMAL_MULTIPLY:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type) {
                return false;
            }
            if (!((ins.result_type == TQEX_TCR_I32 && ins.aux_u8 <= 9u) ||
                  (ins.result_type == TQEX_TCR_I64 && ins.aux_u8 <= 18u))) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type) ||
                (ins.opcode == TQEX_EOP_NEG && tqex_expr::IsUnsignedIntDType(ins.result_type))) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_EQUAL:
        case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN:
        case TQEX_EOP_GREATER_THAN_OR_EQUAL:
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                ins.result_type != TQEX_TCR_BOOL ||
                reg_dtype[ins.src0_reg] != reg_dtype[ins.src1_reg]) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_AND:
        case TQEX_EOP_OR:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                ins.result_type != TQEX_TCR_BOOL || reg_dtype[ins.src0_reg] != TQEX_TCR_BOOL ||
                reg_dtype[ins.src1_reg] != TQEX_TCR_BOOL) {
                return false;
            }
            meta.src0_dtype[pc] = TQEX_TCR_BOOL;
            meta.src1_dtype[pc] = TQEX_TCR_BOOL;
            break;
        case TQEX_EOP_NOT:
        case TQEX_EOP_IS_TRUE:
        case TQEX_EOP_IS_FALSE:
        case TQEX_EOP_IS_NOT_TRUE:
        case TQEX_EOP_IS_NOT_FALSE:
            if (!has_reg(ins.src0_reg) || ins.result_type != TQEX_TCR_BOOL ||
                reg_dtype[ins.src0_reg] != TQEX_TCR_BOOL) {
                return false;
            }
            meta.src0_dtype[pc] = TQEX_TCR_BOOL;
            break;
        case TQEX_EOP_IS_NULL:
        case TQEX_EOP_IS_NOT_NULL:
            if (!has_reg(ins.src0_reg) || ins.result_type != TQEX_TCR_BOOL) return false;
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_CAST:
        case TQEX_EOP_TRY_CAST: {
            if (!has_reg(ins.src0_reg)) return false;
            const uint8_t sdt = reg_dtype[ins.src0_reg];
            if (sdt == TQEX_TCR_VARCHAR || sdt == TQEX_TCR_I128) return false;
            if ((ins.flags & tqex_expr_cast::kLogicalCast) &&
                !tqex_expr_cast::ValidSpec(ins.imm_u64, sdt, ins.result_type)) return false;
            if (ins.opcode == TQEX_EOP_TRY_CAST) {
                if (ins.aux_u8 == 1u) {
                    if (sdt != TQEX_TCR_I32 || ins.result_type != TQEX_TCR_I64) return false;
                } else if (ins.aux_u8 == 2u) {
                    if (sdt != TQEX_TCR_I64 || ins.result_type != TQEX_TCR_I32) return false;
                } else if (ins.aux_u8 > 2u) {
                    return false;
                }
            }
            meta.src0_dtype[pc] = sdt;
            break;
        }
        case TQEX_EOP_CASE_WHEN:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || !has_reg(ins.src2_reg) ||
                reg_dtype[ins.src0_reg] != TQEX_TCR_BOOL ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                reg_dtype[ins.src2_reg] != ins.result_type) {
                return false;
            }
            meta.src0_dtype[pc] = TQEX_TCR_BOOL;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_COALESCE:
        case TQEX_EOP_NULLIF:
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type) {
                return false;
            }
            meta.src0_dtype[pc] = ins.result_type;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_DATE_TRUNC_SECOND:
        case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                ins.result_type != TQEX_TCR_I64) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_DATE_TRUNC_DAY:
        case TQEX_EOP_DATE_TRUNC_WEEK:
        case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER:
        case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_TIMESTAMP_TO_DATE:
        case TQEX_EOP_EXTRACT_YEAR:
        case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_EXTRACT_SECOND:
        case TQEX_EOP_EXTRACT_HOUR:
        case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH:
        case TQEX_EOP_EXTRACT_QUARTER:
        case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY:
        case TQEX_EOP_EXTRACT_WEEK:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                (ins.result_type != TQEX_TCR_I32 && ins.result_type != TQEX_TCR_I64)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_EXTRACT_EPOCH:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                (ins.result_type != TQEX_TCR_F64 && ins.result_type != TQEX_TCR_F32)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_FLOOR:
        case TQEX_EOP_CEIL:
        case TQEX_EOP_TRUNC:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_ROUND:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != tqex_expr::kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) || !tqex_expr::IsIntegerDType(reg_dtype[ins.src1_reg])) {
                    return false;
                }
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        case TQEX_EOP_SIGN:
            if (!has_reg(ins.src0_reg) || !tqex_expr::IsNumeric64DType(reg_dtype[ins.src0_reg]) ||
                (ins.result_type != TQEX_TCR_I8 && ins.result_type != TQEX_TCR_I32 &&
                 ins.result_type != TQEX_TCR_I64)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_SQRT:
        case TQEX_EOP_LN:
        case TQEX_EOP_LOG10:
        case TQEX_EOP_EXP:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsFloatDType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_POW:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !tqex_expr::IsFloatDType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_BIT_AND:
        case TQEX_EOP_BIT_OR:
        case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHL:
        case TQEX_EOP_BIT_SHR:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !tqex_expr::IsIntegerDType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = ins.result_type;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_BIT_NOT:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsIntegerDType(ins.result_type)) {
                return false;
            }
            meta.src0_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_EPOCH_MS:
            if (!has_reg(ins.src0_reg) || !tqex_expr::IsIntegerDType(reg_dtype[ins.src0_reg]) ||
                ins.result_type != TQEX_TCR_I64) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_MAKE_DATE:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || !has_reg(ins.src2_reg) ||
                !tqex_expr::IsIntegerDType(reg_dtype[ins.src0_reg]) ||
                !tqex_expr::IsIntegerDType(reg_dtype[ins.src1_reg]) ||
                !tqex_expr::IsIntegerDType(reg_dtype[ins.src2_reg]) ||
                (ins.result_type != TQEX_TCR_I32 && ins.result_type != TQEX_TCR_I64)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            meta.src2_dtype[pc] = reg_dtype[ins.src2_reg];
            break;
        case TQEX_EOP_ADD_MONTHS_INTERVAL:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                (ins.result_type != TQEX_TCR_I32 && ins.result_type != TQEX_TCR_I64)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != tqex_expr::kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) || !tqex_expr::IsIntegerDType(reg_dtype[ins.src1_reg])) {
                    return false;
                }
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        case TQEX_EOP_DECIMAL_ROUND:
        case TQEX_EOP_DECIMAL_TRUNC: {
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type) {
                return false;
            }
            if (!((ins.result_type == TQEX_TCR_I16 && ins.aux_u8 <= 4u) ||
                  (ins.result_type == TQEX_TCR_I32 && ins.aux_u8 <= 9u) ||
                  (ins.result_type == TQEX_TCR_I64 && ins.aux_u8 <= 18u))) {
                return false;
            }
            const uint32_t in_s = static_cast<uint32_t>(ins.imm_u64 & 0xFFFFFFFFULL);
            const uint32_t out_s_p1 = static_cast<uint32_t>(ins.imm_u64 >> 32u);
            if (in_s > 18u || (out_s_p1 > 0u && (out_s_p1 - 1u) > 18u)) {
                return false;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != tqex_expr::kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) || !tqex_expr::IsIntegerDType(reg_dtype[ins.src1_reg])) {
                    return false;
                }
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        }
        default:
            return false;
        }

        reg_dtype[ins.dst_reg] = ins.result_type;
        reg_def[ins.dst_reg] = 1u;
    }

    if (reg_def[prog->output_reg] == 0u || reg_dtype[prog->output_reg] != prog->output_dtype) {
        return false;
    }
    return true;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

struct InlineOpResult64 {
    uint64_t val;
    uint32_t overflow;
    uint32_t _pad;
};

struct InlineEvalResult64 {
    uint64_t val;
    uint8_t valid;
    uint8_t overflow;
    uint8_t _pad[6];
};

// Keep transcendental/rounding/calendar/decimal helpers out-of-line (pure register return)
// so fused aggregation kernels stay low-register and 0-spill on the hot path.
static __device__ __noinline__ InlineOpResult64 EvalMathOp64Inline(
    uint8_t op, uint8_t dst_dt, uint8_t src0_dt, uint8_t src1_dt, uint64_t a, uint64_t b,
    int64_t imm_i64, uint8_t has_reg_b) {
    InlineOpResult64 r{0ULL, 0u, 0u};
    bool ov = false;
    tqex_expr::EvalMathOp64Common(op, dst_dt, src0_dt, src1_dt, a, b, imm_i64, has_reg_b != 0u,
                                  r.val, ov);
    r.overflow = ov ? 1u : 0u;
    return r;
}

static __device__ __noinline__ InlineOpResult64 EvalExtendedOp64Inline(
    uint8_t op, uint8_t dst_dt, uint8_t s0_dt, uint8_t s1_dt, uint8_t s2_dt, uint8_t aux_u8,
    int64_t imm_i64, uint64_t imm_u64, uint64_t a, uint64_t b, uint64_t c, uint8_t has_reg_b) {
    InlineOpResult64 r{0ULL, 0u, 0u};
    bool ov = false;
    switch (op) {
    case TQEX_EOP_EPOCH_MS:
        tqex_expr::EvalEpochMs64(s0_dt, a, r.val, ov);
        break;
    case TQEX_EOP_MAKE_DATE:
        tqex_expr::EvalMakeDate64(s0_dt, s1_dt, s2_dt, dst_dt, a, b, c, r.val, ov);
        break;
    case TQEX_EOP_ADD_MONTHS_INTERVAL:
        tqex_expr::EvalAddMonths64(s0_dt, s1_dt, dst_dt, a, b, imm_i64, has_reg_b != 0u, r.val, ov);
        break;
    case TQEX_EOP_DECIMAL_ROUND:
    case TQEX_EOP_DECIMAL_TRUNC:
        tqex_expr::EvalDecimalRoundTrunc64(op, dst_dt, s1_dt, aux_u8, imm_i64, imm_u64, a, b,
                                           has_reg_b != 0u, r.val, ov);
        break;
    default:
        break;
    }
    r.overflow = ov ? 1u : 0u;
    return r;
}

// Cooperative block-level copy of an inline E3 program + metadata + input descriptors into SMEM.
__device__ inline void LoadInlineProgramToShared(const ExprInlineProgramRef &ref,
                                                 TqexExprProgramDesc &s_prog,
                                                 tqex_expr::ExprProgramMeta &s_meta,
                                                 tqex_expr::ExprDeviceCol *s_inputs) {
    if (ref.active == 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    auto *sp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *dp = reinterpret_cast<const uint32_t *>(ref.d_prog);
    constexpr uint32_t kProgWords = static_cast<uint32_t>(sizeof(TqexExprProgramDesc) / 4u);
    for (uint32_t i = tid; i < kProgWords; i += bdim) {
        sp[i] = dp[i];
    }

    auto *sm = reinterpret_cast<uint32_t *>(&s_meta);
    const auto *dm = reinterpret_cast<const uint32_t *>(ref.d_meta);
    constexpr uint32_t kMetaWords = static_cast<uint32_t>(sizeof(tqex_expr::ExprProgramMeta) / 4u);
    for (uint32_t i = tid; i < kMetaWords; i += bdim) {
        sm[i] = dm[i];
    }

    if (ref.num_inputs > 0u && ref.d_inputs != nullptr) {
        auto *si = reinterpret_cast<uint32_t *>(s_inputs);
        const auto *di = reinterpret_cast<const uint32_t *>(ref.d_inputs);
        const uint32_t col_words =
            ref.num_inputs * static_cast<uint32_t>(sizeof(tqex_expr::ExprDeviceCol) / 4u);
        for (uint32_t i = tid; i < col_words; i += bdim) {
            si[i] = di[i];
        }
    }
    __syncthreads();
}

// Evaluates a validated 64-bit scalar E3 bytecode program for a single row.
// Returns {val, valid, overflow} with exact DuckDB 1.3.0 semantics for opcodes 1..85.
template <typename Load>
__device__ inline InlineEvalResult64 EvalFixedExprWithLoader(
    const TqexExprProgramDesc &prog, const tqex_expr::ExprProgramMeta &meta, Load load) {
    tqex_expr::ExprVmState64 vm;
    vm.valid_mask = 0u;
    uint32_t pending = 0u;
    bool overflow = false;

    auto get_valid = [&](uint8_t r) -> bool { return ((vm.valid_mask >> r) & 1u) != 0u; };
    auto set_valid = [&](uint8_t r, bool v) {
        if (v) vm.valid_mask |= (1u << r);
        else vm.valid_mask &= ~(1u << r);
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc];
        const uint8_t s1_dt = meta.src1_dtype[pc];
        const uint8_t s2_dt = meta.src2_dtype[pc];
        uint8_t chosen = 0u;

        switch (op) {
        case TQEX_EOP_COLUMN: {
            uint64_t val = 0ULL;
            bool v = false;
            load(s0, val, v);
            vm.reg[dst] = val;
            set_valid(dst, v);
            break;
        }
        case TQEX_EOP_CONSTANT: {
            uint64_t val = 0ULL;
            bool v = false;
            tqex_expr::EvalConstScalar64(ins, val, v);
            vm.reg[dst] = val;
            set_valid(dst, v);
            break;
        }
        case TQEX_EOP_REFERENCE:
            vm.reg[dst] = vm.reg[s0];
            set_valid(dst, get_valid(s0));
            break;
        case TQEX_EOP_ADD:
        case TQEX_EOP_SUBTRACT:
        case TQEX_EOP_MULTIPLY:
        case TQEX_EOP_DIVIDE:
        case TQEX_EOP_INT_DIV:
        case TQEX_EOP_MOD:
        case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT:
        case TQEX_EOP_DECIMAL_MULTIPLY: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tqex_expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64,
                                       vm.reg[s0], vm.reg[s1], res, rv, overflow);
                vm.reg[dst] = res;
                set_valid(dst, rv);
            }
            break;
        }
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalUnary64(op, ins.result_type, vm.reg[s0], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_EQUAL:
        case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN:
        case TQEX_EOP_GREATER_THAN_OR_EQUAL: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                const bool r = tqex_expr::EvalCompare64(op, s0_dt, vm.reg[s0], vm.reg[s1]);
                vm.reg[dst] = r ? 1ULL : 0ULL;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_AND: {
            bool ov = false;
            bool oval = false;
            tqex_semantics::SqlAnd(vm.reg[s0] != 0ULL, get_valid(s0), vm.reg[s1] != 0ULL,
                                   get_valid(s1), ov, oval);
            vm.reg[dst] = ov ? 1ULL : 0ULL;
            set_valid(dst, oval);
            break;
        }
        case TQEX_EOP_OR: {
            bool ov = false;
            bool oval = false;
            tqex_semantics::SqlOr(vm.reg[s0] != 0ULL, get_valid(s0), vm.reg[s1] != 0ULL,
                                  get_valid(s1), ov, oval);
            vm.reg[dst] = ov ? 1ULL : 0ULL;
            set_valid(dst, oval);
            break;
        }
        case TQEX_EOP_NOT: {
            const bool av = get_valid(s0);
            vm.reg[dst] = (av && vm.reg[s0] == 0ULL) ? 1ULL : 0ULL;
            set_valid(dst, av);
            break;
        }
        case TQEX_EOP_IS_NULL:
            vm.reg[dst] = get_valid(s0) ? 0ULL : 1ULL;
            set_valid(dst, true);
            break;
        case TQEX_EOP_IS_NOT_NULL:
            vm.reg[dst] = get_valid(s0) ? 1ULL : 0ULL;
            set_valid(dst, true);
            break;
        case TQEX_EOP_CAST:
        case TQEX_EOP_TRY_CAST: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else if (ins.flags & tqex_expr_cast::kLogicalCast) {
                const auto r = tqex_expr_cast::CastLogical64(
                    ins.imm_u64, s0_dt, ins.result_type, vm.reg[s0], op == TQEX_EOP_TRY_CAST);
                vm.reg[dst] = r.value;
                set_valid(dst, r.valid != 0u);
                if (r.failed) overflow = true;
            } else if (op == TQEX_EOP_TRY_CAST) {
                uint64_t res = 0ULL;
                bool tv = false;
                tqex_expr::EvalTryCast64(s0_dt, ins.result_type, ins.aux_u8, vm.reg[s0], res, tv);
                vm.reg[dst] = res;
                set_valid(dst, tv);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalCast64(s0_dt, ins.result_type, vm.reg[s0], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_CASE_WHEN: {
            chosen = (get_valid(s0) && vm.reg[s0] != 0ULL) ? s1 : s2;
            vm.reg[dst] = vm.reg[chosen];
            set_valid(dst, get_valid(chosen));
            break;
        }
        case TQEX_EOP_COALESCE: {
            chosen = get_valid(s0) ? s0 : s1;
            vm.reg[dst] = vm.reg[chosen];
            set_valid(dst, get_valid(chosen));
            break;
        }
        case TQEX_EOP_NULLIF: {
            bool is_null_out = !get_valid(s0);
            if (!is_null_out && get_valid(s1)) {
                is_null_out = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type, vm.reg[s0],
                                                       vm.reg[s1]);
            }
            vm.reg[dst] = is_null_out ? 0ULL : vm.reg[s0];
            set_valid(dst, !is_null_out);
            break;
        }
        case TQEX_EOP_EXTRACT_YEAR:
        case TQEX_EOP_DATE_TRUNC_SECOND:
        case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR:
        case TQEX_EOP_DATE_TRUNC_DAY:
        case TQEX_EOP_DATE_TRUNC_WEEK:
        case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER:
        case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_EXTRACT_SECOND:
        case TQEX_EOP_EXTRACT_HOUR:
        case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH:
        case TQEX_EOP_EXTRACT_QUARTER:
        case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY:
        case TQEX_EOP_EXTRACT_WEEK:
        case TQEX_EOP_EXTRACT_EPOCH:
        case TQEX_EOP_TIMESTAMP_TO_DATE: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool tv = true;
                tqex_expr::EvalTemporal64(op, s0_dt, ins.result_type, vm.reg[s0], res, &tv);
                vm.reg[dst] = res;
                set_valid(dst, tv);
            }
            break;
        }
        case TQEX_EOP_FLOOR:
        case TQEX_EOP_CEIL:
        case TQEX_EOP_TRUNC:
        case TQEX_EOP_ROUND:
        case TQEX_EOP_SIGN:
        case TQEX_EOP_SQRT:
        case TQEX_EOP_POW:
        case TQEX_EOP_LN:
        case TQEX_EOP_LOG10:
        case TQEX_EOP_EXP: {
            const bool has_reg_b =
                (op == TQEX_EOP_POW) ||
                (op == TQEX_EOP_ROUND && s1 != tqex_expr::kExprUnusedReg);
            if (!get_valid(s0) || (has_reg_b && !get_valid(s1))) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                const InlineOpResult64 mr = EvalMathOp64Inline(
                    op, ins.result_type, s0_dt, s1_dt, vm.reg[s0], has_reg_b ? vm.reg[s1] : 0ULL,
                    ins.imm_i64, has_reg_b ? 1u : 0u);
                if (mr.overflow != 0u) overflow = true;
                vm.reg[dst] = mr.val;
                set_valid(dst, mr.overflow == 0u);
            }
            break;
        }
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST: {
            const bool v0 = get_valid(s0);
            const bool v1 = get_valid(s1);
            if (!v0 && !v1) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else if (v0 && !v1) {
                vm.reg[dst] = vm.reg[s0];
                set_valid(dst, true);
            } else if (!v0 && v1) {
                vm.reg[dst] = vm.reg[s1];
                set_valid(dst, true);
            } else {
                const uint8_t cmp_op = (op == TQEX_EOP_GREATEST) ? TQEX_EOP_GREATER_THAN
                                                                 : TQEX_EOP_LESS_THAN;
                const bool take_s1 =
                    tqex_expr::EvalCompare64(cmp_op, ins.result_type, vm.reg[s1], vm.reg[s0]);
                vm.reg[dst] = take_s1 ? vm.reg[s1] : vm.reg[s0];
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_BIT_AND:
        case TQEX_EOP_BIT_OR:
        case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHL:
        case TQEX_EOP_BIT_SHR: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tqex_expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], vm.reg[s1], res, ov);
                if (ov) overflow = true;
                vm.reg[dst] = res;
                set_valid(dst, !ov);
            }
            break;
        }
        case TQEX_EOP_BIT_NOT: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tqex_expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], 0ULL, res, ov);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_valid(s0);
            const bool v1 = get_valid(s1);
            bool is_eq = false;
            if (!v0 && !v1) {
                is_eq = true;
            } else if (v0 && v1) {
                is_eq = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, s0_dt, vm.reg[s0], vm.reg[s1]);
            }
            const bool res = (op == TQEX_EOP_IS_DISTINCT_FROM) ? !is_eq : is_eq;
            vm.reg[dst] = res ? 1ULL : 0ULL;
            set_valid(dst, true);
            break;
        }
        case TQEX_EOP_IS_TRUE:
        case TQEX_EOP_IS_FALSE:
        case TQEX_EOP_IS_NOT_TRUE:
        case TQEX_EOP_IS_NOT_FALSE: {
            vm.reg[dst] = tqex_expr::EvalIsBoolTest(op, vm.reg[s0], get_valid(s0));
            set_valid(dst, true);
            break;
        }
        case TQEX_EOP_EPOCH_MS: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                const InlineOpResult64 er = EvalExtendedOp64Inline(
                    op, ins.result_type, s0_dt, 0u, 0u, ins.aux_u8, ins.imm_i64, ins.imm_u64,
                    vm.reg[s0], 0ULL, 0ULL, 0u);
                if (er.overflow != 0u) overflow = true;
                vm.reg[dst] = er.val;
                set_valid(dst, er.overflow == 0u);
            }
            break;
        }
        case TQEX_EOP_MAKE_DATE: {
            if (!get_valid(s0) || !get_valid(s1) || !get_valid(s2)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                const InlineOpResult64 er = EvalExtendedOp64Inline(
                    op, ins.result_type, s0_dt, s1_dt, s2_dt, ins.aux_u8, ins.imm_i64, ins.imm_u64,
                    vm.reg[s0], vm.reg[s1], vm.reg[s2], 1u);
                if (er.overflow != 0u) overflow = true;
                vm.reg[dst] = er.val;
                set_valid(dst, er.overflow == 0u);
            }
            break;
        }
        case TQEX_EOP_ADD_MONTHS_INTERVAL:
        case TQEX_EOP_DECIMAL_ROUND:
        case TQEX_EOP_DECIMAL_TRUNC: {
            const bool has_reg_b = (s1 != tqex_expr::kExprUnusedReg);
            if (!get_valid(s0) || (has_reg_b && !get_valid(s1))) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                const InlineOpResult64 er = EvalExtendedOp64Inline(
                    op, ins.result_type, s0_dt, s1_dt, 0u, ins.aux_u8, ins.imm_i64, ins.imm_u64,
                    vm.reg[s0], has_reg_b ? vm.reg[s1] : 0ULL, 0ULL, has_reg_b ? 1u : 0u);
                if (er.overflow != 0u) overflow = true;
                vm.reg[dst] = er.val;
                set_valid(dst, er.overflow == 0u);
            }
            break;
        }
        default:
            break;
        }
        if (overflow || pending != 0u) {
            pending = tqex_expr::PropagateRowError(pending, overflow, op, dst, s0, s1, s2, chosen);
            overflow = false;
        }
    }

    const uint8_t out_r = prog.output_reg;
    overflow = ((pending >> out_r) & 1u) != 0u;
    const bool out_valid = get_valid(out_r) && !overflow;
    InlineEvalResult64 out{};
    out.val = out_valid ? vm.reg[out_r] : 0ULL;
    out.valid = out_valid ? 1u : 0u;
    out.overflow = overflow ? 1u : 0u;
    return out;
}

__device__ inline InlineEvalResult64 EvalFixedExprRow64(
    const TqexExprProgramDesc &prog, const tqex_expr::ExprProgramMeta &meta,
    const tqex_expr::ExprDeviceCol *inputs, uint64_t row) {
    auto load = [inputs, row](uint8_t index, uint64_t &val, bool &valid) {
        tqex_expr::LoadScalar64FromCol(inputs[index], row, val, valid);
    };
    return EvalFixedExprWithLoader(prog, meta, load);
}

__device__ inline bool EvalFixedExprRow64(const TqexExprProgramDesc &prog,
                                          const tqex_expr::ExprProgramMeta &meta,
                                          const tqex_expr::ExprDeviceCol *inputs, uint64_t row,
                                          uint64_t &val_out, bool *overflow_flag) {
    const InlineEvalResult64 r = EvalFixedExprRow64(prog, meta, inputs, row);
    if (r.overflow != 0u && overflow_flag != nullptr) *overflow_flag = true;
    val_out = r.val;
    return (r.valid != 0u);
}

// Convenience helper for inline BOOL filter predicates: returns true iff row passes
// (non-NULL and non-zero) without overflow; records overflow into *overflow_flag.
__device__ inline bool EvalInlineFilterRow(const TqexExprProgramDesc &prog,
                                           const tqex_expr::ExprProgramMeta &meta,
                                           const tqex_expr::ExprDeviceCol *inputs, uint64_t row,
                                           bool &overflow_out) {
    const InlineEvalResult64 r = EvalFixedExprRow64(prog, meta, inputs, row);
    if (r.overflow != 0u) {
        overflow_out = true;
        return false;
    }
    return (r.valid != 0u) && (r.val != 0ULL);
}

// Out-of-line register-returning entry point so fused multi-agg kernels avoid
// duplicating the 60-case bytecode switch across template specializations.
static __device__ __noinline__ InlineEvalResult64 EvalFixedExprRow64Call(
    const TqexExprProgramDesc *prog, const tqex_expr::ExprProgramMeta *meta,
    const tqex_expr::ExprDeviceCol *inputs, uint64_t row) {
    return EvalFixedExprRow64(*prog, *meta, inputs, row);
}

// Both register and materialized keys use the logical destination width.
// Truncate sign extension before flipping the sign bit. This transform is
// its own inverse, so the finalizer uses it for decoding as well.
template <typename UInt>
__host__ __device__ inline UInt SignedOrderBits(uint64_t raw) {
    constexpr uint64_t sign = uint64_t(1) << (8 * sizeof(UInt) - 1);
    return static_cast<UInt>(raw ^ sign);
}

// Convert a raw 64-bit register value (in E3 register encoding) to DuckDB total-order key64.
__device__ inline uint64_t EncodeInlineScalarTotalOrderKey64(uint8_t dtype, uint64_t raw) {
    switch (dtype) {
    case TQEX_TCR_I8: return SignedOrderBits<uint8_t>(raw);
    case TQEX_TCR_I16: return SignedOrderBits<uint16_t>(raw);
    case TQEX_TCR_I32: return SignedOrderBits<uint32_t>(raw);
    case TQEX_TCR_I64: return SignedOrderBits<uint64_t>(raw);
    case TQEX_TCR_BOOL:
        return (raw != 0ULL) ? 1ULL : 0ULL;
    case TQEX_TCR_U8:
        return raw & 0xFFULL;
    case TQEX_TCR_U16:
        return raw & 0xFFFFULL;
    case TQEX_TCR_U32:
        return raw & 0xFFFFFFFFULL;
    case TQEX_TCR_U64:
        return raw;
    case TQEX_TCR_F32: {
        const float f =
            tqex_semantics::CanonicalizeF32(tqex_semantics::BitsToFloat(static_cast<uint32_t>(raw)));
        const uint32_t bits = tqex_semantics::FloatToBits(f);
        const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return static_cast<uint64_t>(bits ^ mask);
    }
    case TQEX_TCR_F64: {
        const double d = tqex_semantics::CanonicalizeF64(tqex_semantics::BitsToDouble(raw));
        const uint64_t bits = tqex_semantics::DoubleToBits(d);
        const uint64_t mask =
            (bits & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
        return bits ^ mask;
    }
    default:
        return raw;
    }
}

__device__ inline tqex_semantics::SignedI128 InlineScalarToI128(uint8_t dtype, uint64_t raw) {
    if (tqex_expr::IsSignedIntDType(dtype)) {
        return tqex_semantics::MakeI128FromI64(static_cast<int64_t>(raw));
    }
    if (dtype == TQEX_TCR_BOOL) {
        return tqex_semantics::SignedI128{(raw != 0ULL) ? 1ULL : 0ULL, 0LL};
    }
    if (tqex_expr::IsUnsignedIntDType(dtype)) {
        return tqex_semantics::SignedI128{raw, 0LL};
    }
    if (dtype == TQEX_TCR_F32) {
        return tqex_semantics::MakeI128FromI64(
            static_cast<int64_t>(tqex_semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    }
    if (dtype == TQEX_TCR_F64) {
        return tqex_semantics::MakeI128FromI64(
            static_cast<int64_t>(tqex_semantics::BitsToDouble(raw)));
    }
    return tqex_semantics::MakeI128FromI64(static_cast<int64_t>(raw));
}

__device__ inline double InlineScalarToDouble(uint8_t dtype, uint64_t raw) {
    if (dtype == TQEX_TCR_F64) return tqex_semantics::BitsToDouble(raw);
    if (dtype == TQEX_TCR_F32) {
        return static_cast<double>(tqex_semantics::BitsToFloat(static_cast<uint32_t>(raw)));
    }
    if (tqex_expr::IsSignedIntDType(dtype)) return static_cast<double>(static_cast<int64_t>(raw));
    if (dtype == TQEX_TCR_BOOL) return (raw != 0ULL) ? 1.0 : 0.0;
    return static_cast<double>(raw);
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace tqex_expr_inline
