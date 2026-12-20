// SPDX-License-Identifier: Apache-2.0
// Zero-spill scalar-register (8-reg & 16-reg) inline E3 expression evaluator and
// SMEM-cached Inline64 fused multi-aggregate kernel for hot filter/decimal/CASE/arith scans.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {
namespace {

constexpr uint32_t kFastCompactMaxInstrs = 32u;
constexpr uint32_t kFastCompactMaxInputs = 8u;
constexpr uint32_t kFastAggSmemCacheMax = 3u;

struct CompactInlineProgSmem {
    TqexExprInstr instructions[kFastCompactMaxInstrs];
    tqex_expr::ExprDeviceCol inputs[kFastCompactMaxInputs];
    uint8_t src0_dtype[kFastCompactMaxInstrs];
    uint8_t src1_dtype[kFastCompactMaxInstrs];
    uint16_t num_instructions;
    uint8_t output_reg;
    uint8_t cached;
    uint8_t fast_mode; // 0 = fallback, 1 = 8-reg scalar, 2 = 16-reg scalar
    uint8_t output_dtype;
    uint8_t _pad[2];
};
static_assert(sizeof(CompactInlineProgSmem) <= 1408u,
              "CompactInlineProgSmem must stay lean for 2-block/SM occupancy");

struct EmptyCompactProgSmem {
    uint32_t unused;
};

__host__ __device__ inline bool IsFastInlineScalarOp(uint8_t op) {
    switch (op) {
    case TQEX_EOP_COLUMN:
    case TQEX_EOP_CONSTANT:
    case TQEX_EOP_REFERENCE:
    case TQEX_EOP_ADD:
    case TQEX_EOP_SUBTRACT:
    case TQEX_EOP_MULTIPLY:
    case TQEX_EOP_DIVIDE:
    case TQEX_EOP_INT_DIV:
    case TQEX_EOP_MOD:
    case TQEX_EOP_DECIMAL_ADD:
    case TQEX_EOP_DECIMAL_SUBTRACT:
    case TQEX_EOP_DECIMAL_MULTIPLY:
    case TQEX_EOP_NEG:
    case TQEX_EOP_ABS:
    case TQEX_EOP_EQUAL:
    case TQEX_EOP_NOT_EQUAL:
    case TQEX_EOP_LESS_THAN:
    case TQEX_EOP_LESS_THAN_OR_EQUAL:
    case TQEX_EOP_GREATER_THAN:
    case TQEX_EOP_GREATER_THAN_OR_EQUAL:
    case TQEX_EOP_IS_DISTINCT_FROM:
    case TQEX_EOP_IS_NOT_DISTINCT_FROM:
    case TQEX_EOP_AND:
    case TQEX_EOP_OR:
    case TQEX_EOP_NOT:
    case TQEX_EOP_IS_NULL:
    case TQEX_EOP_IS_NOT_NULL:
    case TQEX_EOP_IS_TRUE:
    case TQEX_EOP_IS_FALSE:
    case TQEX_EOP_IS_NOT_TRUE:
    case TQEX_EOP_IS_NOT_FALSE:
    case TQEX_EOP_CAST:
    case TQEX_EOP_TRY_CAST:
    case TQEX_EOP_CASE_WHEN:
    case TQEX_EOP_COALESCE:
    case TQEX_EOP_NULLIF:
    case TQEX_EOP_GREATEST:
    case TQEX_EOP_LEAST:
    case TQEX_EOP_BIT_AND:
    case TQEX_EOP_BIT_OR:
    case TQEX_EOP_BIT_XOR:
    case TQEX_EOP_BIT_SHL:
    case TQEX_EOP_BIT_SHR:
    case TQEX_EOP_BIT_NOT:
        return true;
    default:
        return false;
    }
}

// Returns 1 if program runs in 8 scalar registers, 2 if 16 scalar registers, 0 if fallback needed.
__host__ __device__ inline uint8_t ClassifyFastInlineProgram(const TqexExprProgramDesc &prog) {
    if (prog.num_instructions == 0u || prog.num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS) return 0u;
    if (prog.max_live_regs > 16u || prog.output_reg >= 16u) return 0u;
    uint8_t max_dst = prog.output_reg;
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        if (!IsFastInlineScalarOp(ins.opcode)) return 0u;
        if (ins.dst_reg >= 16u) return 0u;
        if (ins.dst_reg > max_dst) max_dst = ins.dst_reg;
    }
    return (prog.max_live_regs <= 8u && max_dst < 8u) ? 1u : 2u;
}

template <bool k16Regs>
__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalFastInlineProgramRowPtr(
    const TqexExprInstr *instrs, uint16_t num_instructions, uint8_t output_reg,
    const uint8_t *src0_dtypes, const uint8_t *src1_dtypes,
    const tqex_expr::ExprDeviceCol *inputs, uint64_t row) {
    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL;
    uint64_t r4 = 0ULL, r5 = 0ULL, r6 = 0ULL, r7 = 0ULL;
    uint64_t r8 = 0ULL, r9 = 0ULL, r10 = 0ULL, r11 = 0ULL;
    uint64_t r12 = 0ULL, r13 = 0ULL, r14 = 0ULL, r15 = 0ULL;
    (void)r8; (void)r9; (void)r10; (void)r11;
    (void)r12; (void)r13; (void)r14; (void)r15;
    uint32_t vmask = 0u;
    uint32_t pending = 0u;

    auto get_r = [&](uint8_t idx) -> uint64_t {
        if constexpr (!k16Regs) {
            switch (idx) {
            case 0u: return r0; case 1u: return r1; case 2u: return r2; case 3u: return r3;
            case 4u: return r4; case 5u: return r5; case 6u: return r6; default: return r7;
            }
        } else {
            switch (idx) {
            case 0u: return r0;   case 1u: return r1;   case 2u: return r2;   case 3u: return r3;
            case 4u: return r4;   case 5u: return r5;   case 6u: return r6;   case 7u: return r7;
            case 8u: return r8;   case 9u: return r9;   case 10u: return r10; case 11u: return r11;
            case 12u: return r12; case 13u: return r13; case 14u: return r14; default: return r15;
            }
        }
    };
    auto set_r = [&](uint8_t idx, uint64_t v) {
        if constexpr (!k16Regs) {
            switch (idx) {
            case 0u: r0 = v; break; case 1u: r1 = v; break; case 2u: r2 = v; break; case 3u: r3 = v; break;
            case 4u: r4 = v; break; case 5u: r5 = v; break; case 6u: r6 = v; break; default: r7 = v; break;
            }
        } else {
            switch (idx) {
            case 0u: r0 = v; break;   case 1u: r1 = v; break;   case 2u: r2 = v; break;   case 3u: r3 = v; break;
            case 4u: r4 = v; break;   case 5u: r5 = v; break;   case 6u: r6 = v; break;   case 7u: r7 = v; break;
            case 8u: r8 = v; break;   case 9u: r9 = v; break;   case 10u: r10 = v; break; case 11u: r11 = v; break;
            case 12u: r12 = v; break; case 13u: r13 = v; break; case 14u: r14 = v; break; default: r15 = v; break;
            }
        }
    };
    auto get_v = [&](uint8_t idx) -> bool { return ((vmask >> idx) & 1u) != 0u; };
    auto set_v = [&](uint8_t idx, bool v) {
        if (v) vmask |= (1u << idx);
        else vmask &= ~(1u << idx);
    };

    for (uint16_t pc = 0u; pc < num_instructions; ++pc) {
        const TqexExprInstr &ins = instrs[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;
        const uint8_t s0_dt = src0_dtypes[pc];
        const uint8_t s1_dt = src1_dtypes[pc];
        uint8_t chosen = 0u;
        bool overflow = false;

        switch (op) {
        case TQEX_EOP_COLUMN: {
            uint64_t val = 0ULL;
            bool v = false;
            tqex_expr::LoadScalar64FromCol(inputs[s0], row, val, v);
            set_r(dst, val);
            set_v(dst, v);
            break;
        }
        case TQEX_EOP_CONSTANT: {
            uint64_t val = 0ULL;
            bool v = false;
            tqex_expr::EvalConstScalar64(ins, val, v);
            set_r(dst, val);
            set_v(dst, v);
            break;
        }
        case TQEX_EOP_REFERENCE:
            set_r(dst, get_r(s0));
            set_v(dst, get_v(s0));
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
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tqex_expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64,
                                       get_r(s0), get_r(s1), res, rv, overflow);
                set_r(dst, res);
                set_v(dst, rv);
            }
            break;
        }
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalUnary64(op, ins.result_type, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        case TQEX_EOP_EQUAL:
        case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN:
        case TQEX_EOP_GREATER_THAN_OR_EQUAL: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                const bool res = tqex_expr::EvalCompare64(op, s0_dt, get_r(s0), get_r(s1));
                set_r(dst, res ? 1ULL : 0ULL);
                set_v(dst, true);
            }
            break;
        }
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            bool eq = (!v0 && !v1);
            if (v0 && v1) {
                eq = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, s0_dt, get_r(s0), get_r(s1));
            }
            set_r(dst, ((op == TQEX_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        }
        case TQEX_EOP_AND: {
            bool ov = false, oval = false;
            tqex_semantics::SqlAnd(get_r(s0) != 0ULL, get_v(s0), get_r(s1) != 0ULL, get_v(s1), ov,
                                   oval);
            set_r(dst, ov ? 1ULL : 0ULL);
            set_v(dst, oval);
            break;
        }
        case TQEX_EOP_OR: {
            bool ov = false, oval = false;
            tqex_semantics::SqlOr(get_r(s0) != 0ULL, get_v(s0), get_r(s1) != 0ULL, get_v(s1), ov,
                                  oval);
            set_r(dst, ov ? 1ULL : 0ULL);
            set_v(dst, oval);
            break;
        }
        case TQEX_EOP_NOT: {
            const bool av = get_v(s0);
            set_r(dst, (av && get_r(s0) == 0ULL) ? 1ULL : 0ULL);
            set_v(dst, av);
            break;
        }
        case TQEX_EOP_IS_NULL:
            set_r(dst, get_v(s0) ? 0ULL : 1ULL);
            set_v(dst, true);
            break;
        case TQEX_EOP_IS_NOT_NULL:
            set_r(dst, get_v(s0) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        case TQEX_EOP_IS_TRUE:
        case TQEX_EOP_IS_FALSE:
        case TQEX_EOP_IS_NOT_TRUE:
        case TQEX_EOP_IS_NOT_FALSE:
            set_r(dst, tqex_expr::EvalIsBoolTest(op, get_r(s0), get_v(s0)));
            set_v(dst, true);
            break;
        case TQEX_EOP_CAST:
        case TQEX_EOP_TRY_CAST: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else if ((ins.flags & tqex_expr_cast::kLogicalCast) != 0u) {
                const auto r = tqex_expr_cast::CastLogical64(
                    ins.imm_u64, s0_dt, ins.result_type, get_r(s0), op == TQEX_EOP_TRY_CAST);
                set_r(dst, r.value);
                set_v(dst, r.valid != 0u);
                if (r.failed) overflow = true;
            } else if (op == TQEX_EOP_TRY_CAST) {
                uint64_t res = 0ULL;
                bool tv = false;
                tqex_expr::EvalTryCast64(s0_dt, ins.result_type, ins.aux_u8, get_r(s0), res, tv);
                set_r(dst, res);
                set_v(dst, tv);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalCast64(s0_dt, ins.result_type, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        case TQEX_EOP_CASE_WHEN: {
            chosen = (get_v(s0) && get_r(s0) != 0ULL) ? s1 : s2;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        }
        case TQEX_EOP_COALESCE: {
            chosen = get_v(s0) ? s0 : s1;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        }
        case TQEX_EOP_NULLIF: {
            bool is_null_out = !get_v(s0);
            if (!is_null_out && get_v(s1)) {
                is_null_out =
                    tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type, get_r(s0), get_r(s1));
            }
            set_r(dst, is_null_out ? 0ULL : get_r(s0));
            set_v(dst, !is_null_out);
            break;
        }
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            if (!v0 && !v1) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else if (v0 && !v1) {
                set_r(dst, get_r(s0));
                set_v(dst, true);
            } else if (!v0 && v1) {
                set_r(dst, get_r(s1));
                set_v(dst, true);
            } else {
                const uint8_t cmp_op =
                    (op == TQEX_EOP_GREATEST) ? TQEX_EOP_GREATER_THAN : TQEX_EOP_LESS_THAN;
                const bool take_s1 =
                    tqex_expr::EvalCompare64(cmp_op, ins.result_type, get_r(s1), get_r(s0));
                set_r(dst, take_s1 ? get_r(s1) : get_r(s0));
                set_v(dst, true);
            }
            break;
        }
        case TQEX_EOP_BIT_AND:
        case TQEX_EOP_BIT_OR:
        case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHL:
        case TQEX_EOP_BIT_SHR: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tqex_expr::EvalBitwiseOp64(op, ins.result_type, get_r(s0), get_r(s1), res, ov);
                if (ov) overflow = true;
                set_r(dst, res);
                set_v(dst, !ov);
            }
            break;
        }
        case TQEX_EOP_BIT_NOT: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tqex_expr::EvalBitwiseOp64(op, ins.result_type, get_r(s0), 0ULL, res, ov);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        default:
            break;
        }
        if (overflow || pending != 0u) {
            pending = tqex_expr::PropagateRowError(pending, overflow, op, dst, s0, s1, s2, chosen);
        }
    }

    const uint8_t out_r = output_reg;
    const bool ovf = ((pending >> out_r) & 1u) != 0u;
    const bool out_valid = get_v(out_r) && !ovf;
    tqex_expr_inline::InlineEvalResult64 out{};
    out.val = out_valid ? get_r(out_r) : 0ULL;
    out.valid = out_valid ? 1u : 0u;
    out.overflow = ovf ? 1u : 0u;
    return out;
}

template <bool k16Regs>
__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalFastInlineProgramRow(
    const TqexExprProgramDesc &prog, const tqex_expr::ExprProgramMeta &meta,
    const tqex_expr::ExprDeviceCol *inputs, uint64_t row) {
    return EvalFastInlineProgramRowPtr<k16Regs>(prog.instructions, prog.num_instructions,
                                                prog.output_reg, meta.src0_dtype, meta.src1_dtype,
                                                inputs, row);
}

__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalInlineProgFastDispatch(
    uint8_t fast_mode, const TqexExprProgramDesc &prog, const tqex_expr::ExprProgramMeta &meta,
    const tqex_expr::ExprDeviceCol *inputs, uint64_t row) {
    if (fast_mode == 1u) return EvalFastInlineProgramRow<false>(prog, meta, inputs, row);
    if (fast_mode == 2u) return EvalFastInlineProgramRow<true>(prog, meta, inputs, row);
    return tqex_expr_inline::EvalFixedExprRow64Call(&prog, &meta, inputs, row);
}

__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalCompactInlineProg(
    const CompactInlineProgSmem &sp, const tqex_expr_inline::ExprInlineProgramRef &ref,
    uint64_t row) {
    if (sp.cached != 0u) {
        if (sp.fast_mode == 1u) {
            return EvalFastInlineProgramRowPtr<false>(sp.instructions, sp.num_instructions,
                                                      sp.output_reg, sp.src0_dtype, sp.src1_dtype,
                                                      sp.inputs, row);
        }
        if (sp.fast_mode == 2u) {
            return EvalFastInlineProgramRowPtr<true>(sp.instructions, sp.num_instructions,
                                                     sp.output_reg, sp.src0_dtype, sp.src1_dtype,
                                                     sp.inputs, row);
        }
    }
    return EvalInlineProgFastDispatch(sp.fast_mode, *ref.d_prog, *ref.d_meta, ref.d_inputs, row);
}

__device__ inline void LoadCompactInlineProgToShared(const tqex_expr_inline::ExprInlineProgramRef &ref,
                                                     CompactInlineProgSmem &dst) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    if (ref.active == 0u || ref.d_prog == nullptr || ref.d_meta == nullptr) {
        if (tid == 0u) {
            dst.num_instructions = 0u;
            dst.output_reg = 0u;
            dst.cached = 0u;
            dst.fast_mode = 0u;
            dst.output_dtype = 0u;
        }
        __syncthreads();
        return;
    }
    const uint16_t ni = ref.d_prog->num_instructions;
    const bool can_cache = (ni <= kFastCompactMaxInstrs) && (ref.num_inputs <= kFastCompactMaxInputs);
    if (can_cache) {
        auto *si = reinterpret_cast<uint32_t *>(dst.instructions);
        const auto *di = reinterpret_cast<const uint32_t *>(ref.d_prog->instructions);
        const uint32_t iw =
            static_cast<uint32_t>(ni) * static_cast<uint32_t>(sizeof(TqexExprInstr) / 4u);
        for (uint32_t i = tid; i < iw; i += bdim) si[i] = di[i];
        for (uint32_t i = tid; i < ni; i += bdim) {
            dst.src0_dtype[i] = ref.d_meta->src0_dtype[i];
            dst.src1_dtype[i] = ref.d_meta->src1_dtype[i];
        }
        if (ref.num_inputs > 0u && ref.d_inputs != nullptr) {
            auto *sc = reinterpret_cast<uint32_t *>(dst.inputs);
            const auto *dc = reinterpret_cast<const uint32_t *>(ref.d_inputs);
            const uint32_t cw =
                ref.num_inputs * static_cast<uint32_t>(sizeof(tqex_expr::ExprDeviceCol) / 4u);
            for (uint32_t i = tid; i < cw; i += bdim) sc[i] = dc[i];
        }
    }
    __syncthreads();
    if (tid == 0u) {
        dst.num_instructions = ni;
        dst.output_reg = ref.d_prog->output_reg;
        dst.cached = can_cache ? 1u : 0u;
        dst.output_dtype = ref.output_dtype;
        dst.fast_mode = ClassifyFastInlineProgram(*ref.d_prog);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Fast16 SMEM-Cached Inline64 Fused Multi-Agg Kernel (Zero Spill, Zero ABI)
// ---------------------------------------------------------------------------

__device__ inline uint64_t Fast16LoadInlineKeyCols(const GaggDeviceCol &c0, const GaggDeviceCol &c1,
                                                   uint32_t r, bool is_pair32) {
    if (is_pair32) {
        const uint64_t a = EncodeTotalOrderKey64Fixed(c0, r) & 0xFFFFFFFFULL;
        const uint64_t b = EncodeTotalOrderKey64Fixed(c1, r) & 0xFFFFFFFFULL;
        return (a << 32u) | b;
    }
    return EncodeTotalOrderKey64Fixed(c0, r);
}

__global__ void Fast16CountOccupiedInline64ExtraKernel(const uint64_t *d_inline_keys,
                                                       const uint32_t *d_inline_rep, uint64_t cap,
                                                       uint32_t extra_slots,
                                                       uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            if (d_inline_rep[cap + e] != kEmptyRowId) ++acc;
        }
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void Fast16CompactInline64MultiAggExtraKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t extra_slots, uint32_t *d_rep_rows,
    AggSoaSet dst_soa, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const bool active = (sl < cap) && (d_inline_keys[sl] != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_rep_rows[g] = d_inline_rep[sl];
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            const uint32_t srep = d_inline_rep[cap + e];
            if (srep != kEmptyRowId) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                d_rep_rows[g] = srep;
                CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(cap + e), dst_soa, g);
            }
        }
    }
}

template <bool kInlineFilter, bool kInlineKeyOrAgg>
__launch_bounds__(256, 2)
__global__ void A4InsertInline64MultiAggFusedFast16Kernel(
    GaggDeviceCol key0, GaggDeviceCol key1, GaggAggSet aggs,
    const GaggInlineAggExprSet *d_inline_exprs, uint8_t is_pair32, uint8_t allow_null_key,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, CompactInlineProgSmem, EmptyCompactProgSmem> s_filt;
    __shared__ std::conditional_t<kInlineKeyOrAgg, CompactInlineProgSmem, EmptyCompactProgSmem> s_key;
    __shared__ std::conditional_t<kInlineKeyOrAgg, CompactInlineProgSmem, EmptyCompactProgSmem>
        s_agg[kInlineKeyOrAgg ? kFastAggSmemCacheMax : 1u];
    __shared__ int8_t s_agg_slot[TQEX_GROUPED_AGG_MAX_AGGS];

    const uint32_t tid = threadIdx.x;
    const uint32_t inline_key_mask = kInlineKeyOrAgg ? d_inline_exprs->inline_key_mask : 0u;
    const uint32_t inline_agg_mask = kInlineKeyOrAgg ? d_inline_exprs->inline_agg_mask : 0u;
    if constexpr (kInlineFilter) {
        LoadCompactInlineProgToShared(d_inline_exprs->filter_prog, s_filt);
    }
    if constexpr (kInlineKeyOrAgg) {
        if ((inline_key_mask & 1u) != 0u) {
            LoadCompactInlineProgToShared(d_inline_exprs->key_progs[0], s_key);
        }
        if (tid < TQEX_GROUPED_AGG_MAX_AGGS) s_agg_slot[tid] = -1;
        __syncthreads();
        uint32_t cached_cnt = 0u;
        uint32_t am = inline_agg_mask;
        while (am != 0u && cached_cnt < kFastAggSmemCacheMax) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
            am &= (am - 1u);
            if (tid == 0u) s_agg_slot[a] = static_cast<int8_t>(cached_cnt);
            LoadCompactInlineProgToShared(d_inline_exprs->agg_progs[a], s_agg[cached_cnt]);
            ++cached_cnt;
        }
    }
    if (tid == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const uint32_t null_slot = static_cast<uint32_t>(cap + 1ULL);
    bool has_prev = false, prev_is_null = false, aborted = false;
    uint64_t prev_key = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_slot = kEmptyRowId, iter = 0u;
    RegCoalSlot s0{};

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
              *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto &fref = d_inline_exprs->filter_prog;
            const auto fres = EvalCompactInlineProg(s_filt, fref, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }

        uint64_t key = 0ULL;
        bool key_is_null = false;
        if constexpr (kInlineKeyOrAgg) {
            if ((inline_key_mask & 1u) != 0u) {
                const auto &kref = d_inline_exprs->key_progs[0];
                const auto kres = EvalCompactInlineProg(s_key, kref, r);
                if (kres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (kres.valid == 0u) key_is_null = true;
                else key = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(kref.output_dtype,
                                                                               kres.val);
            } else if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = Fast16LoadInlineKeyCols(key0, key1, r, is_pair32 != 0u);
            }
        } else {
            if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = Fast16LoadInlineKeyCols(key0, key1, r, is_pair32 != 0u);
            }
        }

        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            if (key_is_null) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
            } else if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                uint64_t sl = SplitMix64(key) & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) { matched = static_cast<uint32_t>(sl); break; }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) { matched = static_cast<uint32_t>(sl); break; }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_slot = matched;
        }

        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                          s_agg_off, comb_on, matched, r);
        }
        if constexpr (kInlineKeyOrAgg) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    comb_on ? FusedMultiCombLookup(s_comb_slot, matched) : kFusedMultiCombSlots;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const int8_t cslot = s_agg_slot[a];
                    tqex_expr_inline::InlineEvalResult64 ares{};
                    uint8_t adt = 0u;
                    if (cslot >= 0) {
                        const CompactInlineProgSmem &sp = s_agg[static_cast<uint32_t>(cslot)];
                        adt = sp.output_dtype;
                        ares = EvalCompactInlineProg(sp, d_inline_exprs->agg_progs[a], r);
                    } else {
                        const auto &aref = d_inline_exprs->agg_progs[a];
                        adt = aref.output_dtype;
                        ares = EvalFastInlineProgramRow<true>(*aref.d_prog, *aref.d_meta,
                                                              aref.d_inputs, r);
                    }
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        FusedMultiCombAccumInlineScalar(aggs.aggs[a], slot_soa.ptrs[a], adt,
                                                        ares.val, cs, s_comb_pool, s_agg_off[a],
                                                        matched);
                    }
                }
                if (agg_ovf) { aborted = true; break; }
            }
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

inline int32_t TryRunA4Inline64MultiAggFusedFast16(
    const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
    TqexGroupAggResultDesc *result, int32_t device_id, ScratchBudgetTracker &tracker,
    bool all_progs_fast16) {
    if (!all_progs_fast16 || ctx.has_any_distinct || ctx.has_any_var ||
        ctx.d_inline_exprs == nullptr || ctx.keys.num_keys == 0u || ctx.keys.num_keys > 2u ||
        ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kFusedMultiAggMaxAggrs) {
        return TQEX_GAGG_ERR_UNSUPPORTED;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (ad.has_filter != 0u || ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT ||
            IsVarOrStdOp(ad.agg_op)) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (ad.agg_op == TQEX_GAGG_OP_COUNT && !is_ia && ad.val_col.is_flex_varchar != 0u &&
            ad.val_transform == TQEX_GAGG_VAL_IDENTITY) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (IsMinMaxOp(ad.agg_op) && !is_ia && IsRowIdMinMaxCol(ad.val_col)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
    }
    auto key_ok = [&](uint32_t k) -> bool {
        if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
            return IsFixed64EncodableDType(
                static_cast<int32_t>(ctx.inline_exprs.key_progs[k].output_dtype));
        }
        return ctx.keys.cols[k].is_flex_varchar == 0u &&
               IsFixed64EncodableDType(ctx.keys.cols[k].dtype);
    };
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (!key_ok(k)) return TQEX_GAGG_ERR_UNSUPPORTED;
    }

    bool inline_pair32 = false;
    bool use_inline64 = false;
    bool allow_null_key = false;
    if (ctx.keys.num_keys == 1u) {
        use_inline64 = true;
        allow_null_key = ((ctx.inline_exprs.inline_key_mask & 1u) != 0u) ||
                         (ctx.keys.cols[0].has_nulls != 0u);
    } else if (ctx.inline_exprs.inline_key_mask == 0u &&
               CanUseSimpleFixedInline64Key(ctx.keys, inline_pair32) && inline_pair32) {
        use_inline64 = true;
    }
    if (!use_inline64) return TQEX_GAGG_ERR_UNSUPPORTED;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        ctx.pending_default_stream_work = false;
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    const uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    if (ht_cap > kFusedMultiAggMaxCap) return TQEX_GAGG_ERR_UNSUPPORTED;

    auto *flags = reinterpret_cast<uint32_t *>(sc.d_base());
    const uint32_t extra_slots = allow_null_key ? 2u : 1u;
    const bool has_filt = ctx.has_inline_filter;
    const bool has_ekey_or_eagg = (ctx.has_inline_key_expr || ctx.has_inline_agg_expr);
    const GaggDeviceCol key0 = ctx.keys.cols[0];
    const GaggDeviceCol key1 = (ctx.keys.num_keys >= 2u) ? ctx.keys.cols[1] : GaggDeviceCol{};

    DeviceBuf d_inline_keys, d_inline_rep, d_slot_soa_buf;
    StreamSyncGuard loop_guard;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;
    for (;;) {
        if (ht_cap > kFusedMultiAggMaxCap) return TQEX_GAGG_ERR_UNSUPPORTED;
        const uint64_t slot_soa_slots = ht_cap + extra_slots;
        const size_t slot_soa_bytes =
            EstimateAggSoaBytes(ctx.aggs, slot_soa_slots, false, true);
        if (static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL))) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
            !d_inline_rep.Alloc(static_cast<size_t>(slot_soa_slots) * sizeof(uint32_t), &tracker) ||
            !d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
        loop_guard.Arm(stream);
        if (!AllocAndInitAggSoa(ctx.aggs, slot_soa_slots, sba, stream, slot_soa, false, true)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF,
                                   static_cast<size_t>(extra_slots) * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        const uint8_t p32 = inline_pair32 ? 1u : 0u;
        const uint8_t anull = allow_null_key ? 1u : 0u;
        if (has_filt && has_ekey_or_eagg) {
            A4InsertInline64MultiAggFusedFast16Kernel<true, true>
                <<<igrid, kBlockThreads, 0, stream>>>(
                    key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                    max_probe, &flags[0], &flags[2]);
        } else if (has_filt) {
            A4InsertInline64MultiAggFusedFast16Kernel<true, false>
                <<<igrid, kBlockThreads, 0, stream>>>(
                    key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                    max_probe, &flags[0], &flags[2]);
        } else {
            A4InsertInline64MultiAggFusedFast16Kernel<false, true>
                <<<igrid, kBlockThreads, 0, stream>>>(
                    key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                    max_probe, &flags[0], &flags[2]);
        }
        Fast16CountOccupiedInline64ExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                 kBlockThreads, 0, stream>>>(
            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, extra_slots,
            &flags[1]);
        uint32_t h_f[3] = {0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(h_f), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        loop_guard.Disarm();
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[2] != 0u) {
            if (ctx.d_external_overflow_flag != nullptr) {
                const uint32_t one = 1u;
                (void)StageH2DAsync(ctx.d_external_overflow_flag, &one, sizeof(uint32_t), stream);
                (void)hipStreamSynchronize(stream);
            }
            return TQEX_GAGG_ERR_OVERFLOW;
        }
        if (h_f[0] != 0u) {
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t grow_shift =
                (ht_cap * 4ULL <= kFusedMultiAggMaxCap && ht_cap < n) ? 2u : 1u;
            ht_cap <<= grow_shift;
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows, d_soa_buf;
    StreamSyncGuard stream_guard;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, false);
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_soa_buf.Alloc(soa_bytes, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(&flags[1], 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);
    Fast16CompactInline64MultiAggExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
        ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
        extra_slots, d_rep_rows.As<uint32_t>(), soa, &flags[1]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr, false,
                                                result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    stream_guard.Disarm();
    result->executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

} // namespace
} // namespace tqex_gagg
