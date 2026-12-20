// SPDX-License-Identifier: Apache-2.0
// Zero-spill scalar-register (8-reg & 16-reg) pre-decoded inline E3 expression evaluator,
// zero-ABI A0 ungrouped fused multi-agg kernel, and SMEM-cached Inline64 fused multi-agg kernel
// for hot filter/decimal/CASE/arith scans.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "kernels/grouped_agg/grouped_agg_internal.hpp"
#include "kernels/grouped_agg/grouped_agg_tiny_alu.hpp"

namespace tqex_gagg {
namespace {

constexpr uint32_t kFastCompactMaxInstrs = TQEX_EXPR_MAX_INSTRUCTIONS; // 64
constexpr uint32_t kFastCompactMaxInputs = 12u;
constexpr uint32_t kFastAggSmemCacheMaxNoFilt = 4u;
constexpr uint32_t kFastAggSmemCacheMaxWithFilt = 3u;
constexpr uint32_t kFast16CombMaxSlots = 256u;

// Pre-decoded 16-byte instruction stored in SMEM:
//   - TQEX_EOP_CONSTANT: imm holds final decoded 64-bit value, aux_flags holds valid (0/1).
//   - TQEX_EOP_DECIMAL_{ADD,SUBTRACT,MULTIPLY}: imm holds pre-computed O(1) max_abs (int64_t).
//   - TQEX_EOP_CAST / TRY_CAST: bit 7 of aux_flags = kLogicalCast, low 4 bits = aux_u8.
//   - s01_dt packs src0_dtype (low 4 bits) and src1_dtype (high 4 bits).
struct FastCompactInstr {
    uint8_t op;
    uint8_t dst;
    uint8_t s0;
    uint8_t s1;
    uint8_t s2;
    uint8_t dt;
    uint8_t s01_dt;
    uint8_t aux_flags;
    uint64_t imm;
};
static_assert(sizeof(FastCompactInstr) == 16u, "FastCompactInstr must be 16 bytes");

struct FastCompactColPtrs {
    const void *data;
    const void *valid; // uint64_t* (bitmask) or uint8_t* (u8), nullptr if non-null
};
static_assert(sizeof(FastCompactColPtrs) == 16u, "FastCompactColPtrs must be 16 bytes");

// Pre-decoded SMEM program descriptor (1,264 bytes -> guarantees >= 2 blocks/SM in 48 KiB SMEM).
struct CompactInlineProgSmem {
    FastCompactInstr instrs[kFastCompactMaxInstrs];       // 1,024 B
    FastCompactColPtrs cols[kFastCompactMaxInputs];       // 192 B
    uint8_t col_tag[kFastCompactMaxInputs];               // 12 B: 0..10 no-null, 16..26 bitmask, 32..42 u8, 0xFF generic
    uint8_t col_dtype[kFastCompactMaxInputs];             // 12 B
    uint8_t col_fw[kFastCompactMaxInputs];                // 12 B
    uint16_t num_instructions;                            // 2 B
    uint8_t output_reg;                                   // 1 B
    uint8_t cached;                                       // 1 B
    uint8_t fast_mode;                                    // 1 B: 0=fallback, 1=8-reg, 2=16-reg
    uint8_t output_dtype;                                 // 1 B
    uint8_t _pad[6];                                      // 6 B
};
static_assert(sizeof(CompactInlineProgSmem) <= 1280u,
              "CompactInlineProgSmem must stay <= 1280 B for 2-block/SM occupancy");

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
    case TQEX_EOP_DECIMAL_DIV:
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
        if (ins.result_type > TQEX_TCR_BOOL) return 0u;
        if (ins.dst_reg >= 16u) return 0u;
        if (ins.dst_reg > max_dst) max_dst = ins.dst_reg;
    }
    return (prog.max_live_regs <= 8u && max_dst < 8u) ? 1u : 2u;
}

__host__ __device__ __forceinline__ int64_t FastDecimalMaxAbsForWidth(uint32_t w) {
    switch (w) {
    case 1u:  return 9LL;
    case 2u:  return 99LL;
    case 3u:  return 999LL;
    case 4u:  return 9999LL;
    case 5u:  return 99999LL;
    case 6u:  return 999999LL;
    case 7u:  return 9999999LL;
    case 8u:  return 99999999LL;
    case 9u:  return 999999999LL;
    case 10u: return 9999999999LL;
    case 11u: return 99999999999LL;
    case 12u: return 999999999999LL;
    case 13u: return 9999999999999LL;
    case 14u: return 99999999999999LL;
    case 15u: return 999999999999999LL;
    case 16u: return 9999999999999999LL;
    case 17u: return 99999999999999999LL;
    case 18u: return 999999999999999999LL;
    default:  return -1LL;
    }
}

__device__ __forceinline__ uint8_t NaturalFixedWidthForDType(uint8_t dt) {
    switch (dt) {
    case TQEX_TCR_I8:
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL: return 1u;
    case TQEX_TCR_I16:
    case TQEX_TCR_U16:  return 2u;
    case TQEX_TCR_I32:
    case TQEX_TCR_U32:
    case TQEX_TCR_F32:  return 4u;
    case TQEX_TCR_I64:
    case TQEX_TCR_U64:
    case TQEX_TCR_F64:  return 8u;
    default:            return 0u;
    }
}

__device__ __forceinline__ uint8_t ComputeFastColTag(const tqex_expr::ExprDeviceCol &c) {
    if (c.dtype > TQEX_TCR_BOOL) return 0xFFu;
    const uint8_t nw = NaturalFixedWidthForDType(c.dtype);
    if (nw == 0u) return 0xFFu;
    if (c.fixed_width != 0u && c.fixed_width != nw && c.dtype != TQEX_TCR_F32 &&
        c.dtype != TQEX_TCR_F64) {
        return 0xFFu;
    }
    if (c.has_nulls == 0u) return c.dtype;
    if (c.valid_is_u8 != 0u) {
        return (c.valid_u8 == nullptr) ? c.dtype : static_cast<uint8_t>(32u + c.dtype);
    }
    return (c.valid_bits == nullptr) ? c.dtype : static_cast<uint8_t>(16u + c.dtype);
}

__device__ __forceinline__ void LoadFastCompactCol(const CompactInlineProgSmem &sp, uint8_t idx,
                                                   uint64_t row, uint64_t &val_out,
                                                   bool &valid_out) {
    const uint8_t tag = sp.col_tag[idx];
    const void *data = sp.cols[idx].data;
    if (tag < 16u) {
        valid_out = true;
    } else if (tag < 32u) {
        const auto *vb = static_cast<const uint64_t *>(sp.cols[idx].valid);
        valid_out = (((vb[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
        if (!valid_out) { val_out = 0ULL; return; }
    } else if (tag < 48u) {
        const auto *vu = static_cast<const uint8_t *>(sp.cols[idx].valid);
        valid_out = (vu[row] != 0u);
        if (!valid_out) { val_out = 0ULL; return; }
    } else {
        tqex_expr::ExprDeviceCol tmp{};
        tmp.data = data;
        tmp.dtype = sp.col_dtype[idx];
        tmp.fixed_width = sp.col_fw[idx];
        const void *vp = sp.cols[idx].valid;
        tmp.has_nulls = (vp != nullptr) ? 1u : 0u;
        tmp.valid_is_u8 = (tag == 0xFEu) ? 1u : 0u;
        if (tmp.valid_is_u8 != 0u) tmp.valid_u8 = static_cast<const uint8_t *>(vp);
        else tmp.valid_bits = static_cast<const uint64_t *>(vp);
        tqex_expr::LoadScalar64FromCol(tmp, row, val_out, valid_out);
        return;
    }

    switch (tag & 15u) {
    case TQEX_TCR_I32:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[row]));
        return;
    case TQEX_TCR_I64:
        val_out = static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]);
        return;
    case TQEX_TCR_I16:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(data)[row]));
        return;
    case TQEX_TCR_I8:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(data)[row]));
        return;
    case TQEX_TCR_U8:
        val_out = static_cast<uint64_t>(static_cast<const uint8_t *>(data)[row]);
        return;
    case TQEX_TCR_U16:
        val_out = static_cast<uint64_t>(static_cast<const uint16_t *>(data)[row]);
        return;
    case TQEX_TCR_U32:
        val_out = static_cast<uint64_t>(static_cast<const uint32_t *>(data)[row]);
        return;
    case TQEX_TCR_U64:
        val_out = static_cast<const uint64_t *>(data)[row];
        return;
    case TQEX_TCR_F32:
        val_out = tqex_semantics::FloatToBits(static_cast<const float *>(data)[row]);
        return;
    case TQEX_TCR_F64:
        val_out = tqex_semantics::DoubleToBits(static_cast<const double *>(data)[row]);
        return;
    case TQEX_TCR_BOOL:
        val_out = (static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL;
        return;
    default:
        val_out = 0ULL;
        valid_out = false;
        return;
    }
}

__device__ __forceinline__ bool FastEvalCompare64(uint8_t op, uint8_t dt, uint64_t a, uint64_t b) {
    if (dt <= TQEX_TCR_I64) {
        const int64_t sa = static_cast<int64_t>(a);
        const int64_t sb = static_cast<int64_t>(b);
        switch (op) {
        case TQEX_EOP_EQUAL:                 return sa == sb;
        case TQEX_EOP_NOT_EQUAL:             return sa != sb;
        case TQEX_EOP_LESS_THAN:             return sa < sb;
        case TQEX_EOP_LESS_THAN_OR_EQUAL:    return sa <= sb;
        case TQEX_EOP_GREATER_THAN:          return sa > sb;
        case TQEX_EOP_GREATER_THAN_OR_EQUAL: return sa >= sb;
        default:                             return false;
        }
    }
    if ((dt >= TQEX_TCR_U8 && dt <= TQEX_TCR_U64) || dt == TQEX_TCR_BOOL) {
        switch (op) {
        case TQEX_EOP_EQUAL:                 return a == b;
        case TQEX_EOP_NOT_EQUAL:             return a != b;
        case TQEX_EOP_LESS_THAN:             return a < b;
        case TQEX_EOP_LESS_THAN_OR_EQUAL:    return a <= b;
        case TQEX_EOP_GREATER_THAN:          return a > b;
        case TQEX_EOP_GREATER_THAN_OR_EQUAL: return a >= b;
        default:                             return false;
        }
    }
    return tqex_expr::EvalCompare64(op, dt, a, b);
}

// Pre-decoded zero-spill scalar-register evaluator operating directly on CompactInlineProgSmem.
// k16Regs = false keeps only 8 scalar 64-bit registers (16x 32-bit regs, zero .local memory).
template <bool k16Regs>
__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalFastCompactProgSmem(
    const CompactInlineProgSmem &sp, uint64_t row) {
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

    const uint16_t ni = sp.num_instructions;
    for (uint16_t pc = 0u; pc < ni; ++pc) {
        const FastCompactInstr ins = sp.instrs[pc];
        const uint8_t op = ins.op;
        const uint8_t dst = ins.dst;
        const uint8_t s0 = ins.s0;
        const uint8_t s1 = ins.s1;
        const uint8_t s2 = ins.s2;
        const uint8_t s0_dt = ins.s01_dt & 0x0Fu;
        const uint8_t s1_dt = ins.s01_dt >> 4u;
        uint8_t chosen = 0u;
        bool overflow = false;

        switch (op) {
        case TQEX_EOP_COLUMN: {
            uint64_t val = 0ULL;
            bool v = false;
            LoadFastCompactCol(sp, s0, row, val, v);
            set_r(dst, val);
            set_v(dst, v);
            break;
        }
        case TQEX_EOP_CONSTANT:
            set_r(dst, ins.imm);
            set_v(dst, ins.aux_flags != 0u);
            break;
        case TQEX_EOP_REFERENCE:
            set_r(dst, get_r(s0));
            set_v(dst, get_v(s0));
            break;
        case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT:
        case TQEX_EOP_DECIMAL_MULTIPLY: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                int64_t res = 0LL;
                const int64_t sa = static_cast<int64_t>(get_r(s0));
                const int64_t sb = static_cast<int64_t>(get_r(s1));
                const bool ok =
                    (op == TQEX_EOP_DECIMAL_ADD)
                        ? tqex_semantics::CheckedAddI64(sa, sb, res)
                        : ((op == TQEX_EOP_DECIMAL_SUBTRACT)
                               ? tqex_semantics::CheckedSubI64(sa, sb, res)
                               : tqex_semantics::CheckedMulI64(sa, sb, res));
                const int64_t max_abs = static_cast<int64_t>(ins.imm);
                if (!ok || max_abs < 0LL || res < -max_abs || res > max_abs ||
                    (ins.dt == TQEX_TCR_I32 && (res < INT32_MIN || res > INT32_MAX))) {
                    overflow = true;
                    set_r(dst, 0ULL);
                    set_v(dst, false);
                } else {
                    set_r(dst, static_cast<uint64_t>(res));
                    set_v(dst, true);
                }
            }
            break;
        }
        case TQEX_EOP_ADD:
        case TQEX_EOP_SUBTRACT:
        case TQEX_EOP_MULTIPLY: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else if (ins.dt == TQEX_TCR_I32) {
                int32_t ir = 0;
                const int32_t ia = static_cast<int32_t>(static_cast<int64_t>(get_r(s0)));
                const int32_t ib = static_cast<int32_t>(static_cast<int64_t>(get_r(s1)));
                const bool ok =
                    (op == TQEX_EOP_ADD)
                        ? tqex_semantics::CheckedAddI32(ia, ib, ir)
                        : ((op == TQEX_EOP_SUBTRACT)
                               ? tqex_semantics::CheckedSubI32(ia, ib, ir)
                               : tqex_semantics::CheckedMulI32(ia, ib, ir));
                if (!ok) {
                    overflow = true;
                    set_r(dst, 0ULL);
                    set_v(dst, false);
                } else {
                    set_r(dst, static_cast<uint64_t>(static_cast<int64_t>(ir)));
                    set_v(dst, true);
                }
            } else if (ins.dt == TQEX_TCR_I64) {
                int64_t sr = 0LL;
                const int64_t sa = static_cast<int64_t>(get_r(s0));
                const int64_t sb = static_cast<int64_t>(get_r(s1));
                const bool ok =
                    (op == TQEX_EOP_ADD)
                        ? tqex_semantics::CheckedAddI64(sa, sb, sr)
                        : ((op == TQEX_EOP_SUBTRACT)
                               ? tqex_semantics::CheckedSubI64(sa, sb, sr)
                               : tqex_semantics::CheckedMulI64(sa, sb, sr));
                if (!ok) {
                    overflow = true;
                    set_r(dst, 0ULL);
                    set_v(dst, false);
                } else {
                    set_r(dst, static_cast<uint64_t>(sr));
                    set_v(dst, true);
                }
            } else if (ins.dt == TQEX_TCR_F64) {
                const double da = tqex_semantics::BitsToDouble(get_r(s0));
                const double db = tqex_semantics::BitsToDouble(get_r(s1));
                const double dr = (op == TQEX_EOP_ADD) ? (da + db)
                                                       : ((op == TQEX_EOP_SUBTRACT) ? (da - db) : (da * db));
                set_r(dst, tqex_semantics::DoubleToBits(dr));
                set_v(dst, true);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tqex_expr::EvalArith64(op, ins.dt, s0_dt, s1_dt, ins.aux_flags,
                                       static_cast<int64_t>(ins.imm), get_r(s0), get_r(s1), res, rv,
                                       overflow);
                set_r(dst, res);
                set_v(dst, rv);
            }
            break;
        }
        case TQEX_EOP_DIVIDE:
        case TQEX_EOP_INT_DIV:
        case TQEX_EOP_MOD:
        case TQEX_EOP_DECIMAL_DIV: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tqex_expr::EvalArith64(op, ins.dt, s0_dt, s1_dt, ins.aux_flags,
                                       static_cast<int64_t>(ins.imm), get_r(s0), get_r(s1), res, rv,
                                       overflow);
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
                tqex_expr::EvalUnary64(op, ins.dt, get_r(s0), res, overflow);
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
                const bool res = FastEvalCompare64(op, s0_dt, get_r(s0), get_r(s1));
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
                eq = FastEvalCompare64(TQEX_EOP_EQUAL, s0_dt, get_r(s0), get_r(s1));
            }
            set_r(dst, ((op == TQEX_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        }
        case TQEX_EOP_AND: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            const bool a0 = (get_r(s0) != 0ULL);
            const bool a1 = (get_r(s1) != 0ULL);
            if ((v0 && !a0) || (v1 && !a1)) {
                set_r(dst, 0ULL);
                set_v(dst, true);
            } else if (v0 && v1) {
                set_r(dst, 1ULL);
                set_v(dst, true);
            } else {
                set_r(dst, 0ULL);
                set_v(dst, false);
            }
            break;
        }
        case TQEX_EOP_OR: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            const bool a0 = (get_r(s0) != 0ULL);
            const bool a1 = (get_r(s1) != 0ULL);
            if ((v0 && a0) || (v1 && a1)) {
                set_r(dst, 1ULL);
                set_v(dst, true);
            } else if (v0 && v1) {
                set_r(dst, 0ULL);
                set_v(dst, true);
            } else {
                set_r(dst, 0ULL);
                set_v(dst, false);
            }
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
            } else if ((ins.aux_flags & 0x80u) != 0u) {
                const auto r = tqex_expr_cast::CastLogical64(
                    ins.imm, s0_dt, ins.dt, get_r(s0), op == TQEX_EOP_TRY_CAST);
                set_r(dst, r.value);
                set_v(dst, r.valid != 0u);
                if (r.failed) overflow = true;
            } else if (op == TQEX_EOP_TRY_CAST) {
                uint64_t res = 0ULL;
                bool tv = false;
                tqex_expr::EvalTryCast64(s0_dt, ins.dt, ins.aux_flags & 0x7Fu, get_r(s0), res, tv);
                set_r(dst, res);
                set_v(dst, tv);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalCast64(s0_dt, ins.dt, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, !overflow);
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
                is_null_out = FastEvalCompare64(TQEX_EOP_EQUAL, ins.dt, get_r(s0), get_r(s1));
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
                const bool take_s1 = FastEvalCompare64(cmp_op, ins.dt, get_r(s1), get_r(s0));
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
                tqex_expr::EvalBitwiseOp64(op, ins.dt, get_r(s0), get_r(s1), res, ov);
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
                tqex_expr::EvalBitwiseOp64(op, ins.dt, get_r(s0), 0ULL, res, ov);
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

    const uint8_t out_r = sp.output_reg;
    const bool ovf = ((pending >> out_r) & 1u) != 0u;
    const bool out_valid = get_v(out_r) && !ovf;
    tqex_expr_inline::InlineEvalResult64 out{};
    out.val = out_valid ? get_r(out_r) : 0ULL;
    out.valid = out_valid ? 1u : 0u;
    out.overflow = ovf ? 1u : 0u;
    return out;
}

// Fallback uncached evaluator (used only by fallback A0 kernels when a non-fast16 program is mixed).
template <bool k16Regs>
__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalFastInlineProgramRow(
    const TqexExprProgramDesc &prog, const tqex_expr::ExprProgramMeta &meta,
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

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc];
        const uint8_t s1_dt = meta.src1_dtype[pc];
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
        case TQEX_EOP_DECIMAL_MULTIPLY:
        case TQEX_EOP_DECIMAL_DIV: {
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
                set_r(dst, FastEvalCompare64(op, s0_dt, get_r(s0), get_r(s1)) ? 1ULL : 0ULL);
                set_v(dst, true);
            }
            break;
        }
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            bool eq = (!v0 && !v1);
            if (v0 && v1) eq = FastEvalCompare64(TQEX_EOP_EQUAL, s0_dt, get_r(s0), get_r(s1));
            set_r(dst, ((op == TQEX_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        }
        case TQEX_EOP_AND: {
            bool ov = false, oval = false;
            tqex_semantics::SqlAnd(get_r(s0) != 0ULL, get_v(s0), get_r(s1) != 0ULL, get_v(s1), ov, oval);
            set_r(dst, ov ? 1ULL : 0ULL);
            set_v(dst, oval);
            break;
        }
        case TQEX_EOP_OR: {
            bool ov = false, oval = false;
            tqex_semantics::SqlOr(get_r(s0) != 0ULL, get_v(s0), get_r(s1) != 0ULL, get_v(s1), ov, oval);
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
                set_v(dst, !overflow);
            }
            break;
        }
        case TQEX_EOP_CASE_WHEN:
            chosen = (get_v(s0) && get_r(s0) != 0ULL) ? s1 : s2;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        case TQEX_EOP_COALESCE:
            chosen = get_v(s0) ? s0 : s1;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        case TQEX_EOP_NULLIF: {
            bool is_null_out = !get_v(s0);
            if (!is_null_out && get_v(s1)) {
                is_null_out = FastEvalCompare64(TQEX_EOP_EQUAL, ins.result_type, get_r(s0), get_r(s1));
            }
            set_r(dst, is_null_out ? 0ULL : get_r(s0));
            set_v(dst, !is_null_out);
            break;
        }
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            if (!v0 && !v1) { set_r(dst, 0ULL); set_v(dst, false); }
            else if (v0 && !v1) { set_r(dst, get_r(s0)); set_v(dst, true); }
            else if (!v0 && v1) { set_r(dst, get_r(s1)); set_v(dst, true); }
            else {
                const uint8_t cmp_op =
                    (op == TQEX_EOP_GREATEST) ? TQEX_EOP_GREATER_THAN : TQEX_EOP_LESS_THAN;
                const bool take_s1 = FastEvalCompare64(cmp_op, ins.result_type, get_r(s1), get_r(s0));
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

    const uint8_t out_r = prog.output_reg;
    const bool ovf = ((pending >> out_r) & 1u) != 0u;
    const bool out_valid = get_v(out_r) && !ovf;
    tqex_expr_inline::InlineEvalResult64 out{};
    out.val = out_valid ? get_r(out_r) : 0ULL;
    out.valid = out_valid ? 1u : 0u;
    out.overflow = ovf ? 1u : 0u;
    return out;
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
        if (sp.fast_mode == 1u) return EvalFastCompactProgSmem<false>(sp, row);
        if (sp.fast_mode == 2u) return EvalFastCompactProgSmem<true>(sp, row);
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
        for (uint32_t pc = tid; pc < ni; pc += bdim) {
            const TqexExprInstr &src = ref.d_prog->instructions[pc];
            FastCompactInstr fi{};
            fi.op = src.opcode;
            fi.dst = src.dst_reg;
            fi.s0 = src.src0_reg;
            fi.s1 = src.src1_reg;
            fi.s2 = src.src2_reg;
            fi.dt = src.result_type;
            fi.s01_dt = static_cast<uint8_t>((ref.d_meta->src0_dtype[pc] & 0x0Fu) |
                                             ((ref.d_meta->src1_dtype[pc] & 0x0Fu) << 4u));
            if (src.opcode == TQEX_EOP_CONSTANT) {
                uint64_t cv = 0ULL;
                bool cval = false;
                tqex_expr::EvalConstScalar64(src, cv, cval);
                fi.imm = cv;
                fi.aux_flags = cval ? 1u : 0u;
            } else if (src.opcode == TQEX_EOP_DECIMAL_ADD ||
                       src.opcode == TQEX_EOP_DECIMAL_SUBTRACT ||
                       src.opcode == TQEX_EOP_DECIMAL_MULTIPLY) {
                const uint32_t w = tqex_expr::ResolveDecimalWidth(
                    src.aux_u8, src.imm_i64, (src.result_type == TQEX_TCR_I32) ? 9u : 18u);
                fi.imm = static_cast<uint64_t>(FastDecimalMaxAbsForWidth(w));
                fi.aux_flags = src.aux_u8;
            } else if (src.opcode == TQEX_EOP_CAST || src.opcode == TQEX_EOP_TRY_CAST) {
                fi.imm = src.imm_u64;
                fi.aux_flags = static_cast<uint8_t>(
                    (src.aux_u8 & 0x7Fu) |
                    (((src.flags & tqex_expr_cast::kLogicalCast) != 0u) ? 0x80u : 0u));
            } else {
                fi.imm = src.imm_u64;
                fi.aux_flags = src.aux_u8;
            }
            dst.instrs[pc] = fi;
        }
        if (ref.num_inputs > 0u && ref.d_inputs != nullptr) {
            for (uint32_t c = tid; c < ref.num_inputs; c += bdim) {
                const tqex_expr::ExprDeviceCol &in_c = ref.d_inputs[c];
                dst.cols[c].data = in_c.data;
                if (in_c.has_nulls == 0u) {
                    dst.cols[c].valid = nullptr;
                } else if (in_c.valid_is_u8 != 0u) {
                    dst.cols[c].valid = in_c.valid_u8;
                } else {
                    dst.cols[c].valid = in_c.valid_bits;
                }
                uint8_t tag = ComputeFastColTag(in_c);
                if (tag == 0xFFu && in_c.has_nulls != 0u && in_c.valid_is_u8 != 0u) tag = 0xFEu;
                dst.col_tag[c] = tag;
                dst.col_dtype[c] = in_c.dtype;
                dst.col_fw[c] = in_c.fixed_width;
            }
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
// Zero-ABI, Zero-Spill A0 Ungrouped Fused Multi-Agg Kernel (<= 4 aggs)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void Fast16AccumPlainColToPartial(const GaggAggDesc &ad, uint64_t r,
                                                             GaggPartialAggState &acc,
                                                             uint32_t *d_overflow) {
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
        acc.u0 += 1ULL;
        return;
    }
    if (!ColRowValidFixed(ad.val_col, r)) return;
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        acc.u0 += 1ULL;
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = LoadNumericAsI128Fixed(ad.val_col, r);
        tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
        tqex_semantics::SignedI128 next{};
        if (!tqex_semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
        acc.u0 = next.lo;
        acc.u1 = static_cast<uint64_t>(next.hi);
        acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_SUM_F64: {
        const double x = LoadNumericAsDoubleFixed(ad.val_col, r);
        acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = LoadNumericAsI128Fixed(ad.val_col, r);
            tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
            tqex_semantics::SignedI128 next{};
            (void)tqex_semantics::CheckedAddI128(cur, v, next);
            acc.u0 = next.lo;
            acc.u1 = static_cast<uint64_t>(next.hi);
            acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        } else {
            const double x = LoadNumericAsDoubleFixed(ad.val_col, r);
            acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        }
        acc.u3 += 1ULL;
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        const uint64_t ok = EncodeTotalOrderKey64Fixed(ad.val_col, r);
        if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP: {
        WelfordState wf{acc.u3, acc.d0, acc.d1};
        WelfordAdd(wf, LoadNumericAsDoubleFixed(ad.val_col, r));
        acc.u3 = wf.count;
        acc.d0 = wf.mean;
        acc.d1 = wf.m2;
        break;
    }
    default:
        break;
    }
}

template <bool kInlineFilter, bool kInlineAggExpr, bool k16Regs>
__launch_bounds__(256, 2)
__global__ void A0FusedMultiAggFastKernel(
    const GaggAggDesc *__restrict__ d_ads, uint32_t num_aggs, const uint64_t *global_filter,
    const GaggInlineAggExprSet *__restrict__ d_inline_exprs,
    const uint32_t *__restrict__ d_active_rows_or_null, uint64_t num_rows,
    GaggPartialAggState *__restrict__ block_out, uint32_t *__restrict__ d_overflow) {
    constexpr uint32_t kMaxFusedA0 = 4u;
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ GaggAggDesc s_ad[kMaxFusedA0];
    __shared__ std::conditional_t<kInlineFilter, CompactInlineProgSmem, EmptyCompactProgSmem> s_filt;
    __shared__ std::conditional_t<kInlineAggExpr, CompactInlineProgSmem, EmptyCompactProgSmem>
        s_agg[kInlineAggExpr ? kMaxFusedA0 : 1u];

    const uint32_t tid = threadIdx.x;
    if (tid < num_aggs && tid < kMaxFusedA0) {
        s_ad[tid] = d_ads[tid];
    }
    if constexpr (kInlineFilter) {
        LoadCompactInlineProgToShared(d_inline_exprs->filter_prog, s_filt);
    }
    const uint32_t inline_agg_mask = kInlineAggExpr ? d_inline_exprs->inline_agg_mask : 0u;
    if constexpr (kInlineAggExpr) {
        for (uint32_t a = 0u; a < num_aggs && a < kMaxFusedA0; ++a) {
            if ((inline_agg_mask & (1u << a)) != 0u) {
                LoadCompactInlineProgToShared(d_inline_exprs->agg_progs[a], s_agg[a]);
            }
        }
    }
    __syncthreads();

    GaggPartialAggState acc0 = (num_aggs > 0u) ? IdentityPartial(s_ad[0]) : GaggPartialAggState{};
    GaggPartialAggState acc1 = (num_aggs > 1u) ? IdentityPartial(s_ad[1]) : GaggPartialAggState{};
    GaggPartialAggState acc2 = (num_aggs > 2u) ? IdentityPartial(s_ad[2]) : GaggPartialAggState{};
    GaggPartialAggState acc3 = (num_aggs > 3u) ? IdentityPartial(s_ad[3]) : GaggPartialAggState{};

    auto accum_one = [&](uint32_t a, GaggPartialAggState &acc, uint64_t r, bool &aborted) {
        const GaggAggDesc &ad = s_ad[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) return;
        if constexpr (kInlineAggExpr) {
            if ((inline_agg_mask & (1u << a)) != 0u) {
                const auto ares = EvalFastCompactProgSmem<k16Regs>(s_agg[a], r);
                if (ares.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    return;
                }
                if (ares.valid != 0u) {
                    AccumulateInlineScalarToPartial(ad, s_agg[a].output_dtype, ares.val, acc,
                                                    d_overflow);
                }
                return;
            }
        }
        Fast16AccumPlainColToPartial(ad, r, acc, d_overflow);
    };

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    bool aborted = false;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r =
            d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalFastCompactProgSmem<k16Regs>(s_filt, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        if (num_aggs > 0u) { accum_one(0u, acc0, r, aborted); if (aborted) break; }
        if (num_aggs > 1u) { accum_one(1u, acc1, r, aborted); if (aborted) break; }
        if (num_aggs > 2u) { accum_one(2u, acc2, r, aborted); if (aborted) break; }
        if (num_aggs > 3u) { accum_one(3u, acc3, r, aborted); if (aborted) break; }
    }

    auto reduce_one = [&](uint32_t a, const GaggPartialAggState &acc) {
        s_part[tid] = acc;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) CombinePartialInPlace(s_ad[a], s_part[tid], s_part[tid + s], d_overflow);
            __syncthreads();
        }
        if (tid == 0u) block_out[static_cast<size_t>(a) * gridDim.x + blockIdx.x] = s_part[0];
        __syncthreads();
    };
    if (num_aggs > 0u) reduce_one(0u, acc0);
    if (num_aggs > 1u) reduce_one(1u, acc1);
    if (num_aggs > 2u) reduce_one(2u, acc2);
    if (num_aggs > 3u) reduce_one(3u, acc3);
}

inline bool TryLaunchA0FusedMultiAggFast(
    hipStream_t stream, const GaggResolvedContext &ctx, uint32_t nblocks,
    GaggPartialAggState *d_part, uint32_t *d_overflow, void *d_stage_buf, size_t stage_cap,
    uint8_t max_fast_mode) {
    if (max_fast_mode == 0u || ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > 4u) return false;
    if (ctx.has_inline_filter && ctx.inline_exprs.filter_prog.num_inputs > kFastCompactMaxInputs) {
        return false;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) return false;
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (is_ia && ctx.inline_exprs.agg_progs[a].num_inputs > kFastCompactMaxInputs) return false;
        if (ad.agg_op != TQEX_GAGG_OP_COUNT_STAR && !is_ia) {
            if (ad.val_col.is_flex_varchar != 0u) return false;
            if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) return false;
        }
    }
    const size_t ads_bytes = AlignUp(sizeof(GaggAggDesc) * ctx.aggs.num_aggs);
    const size_t ie_bytes = AlignUp(sizeof(GaggInlineAggExprSet));
    if (stage_cap < ads_bytes + ie_bytes) return false;

    auto *d_ads = static_cast<GaggAggDesc *>(d_stage_buf);
    auto *d_ie = reinterpret_cast<GaggInlineAggExprSet *>(
        static_cast<uint8_t *>(d_stage_buf) + ads_bytes);
    if (!StageH2DAsync(d_ads, ctx.aggs.aggs, sizeof(GaggAggDesc) * ctx.aggs.num_aggs, stream) ||
        !StageH2DAsync(d_ie, &ctx.inline_exprs, sizeof(GaggInlineAggExprSet), stream)) {
        return false;
    }

    const bool has_filt = ctx.has_inline_filter;
    const bool has_agg = ctx.has_inline_agg_expr;
    const bool use16 = (max_fast_mode == 2u);
    auto launch = [&](auto f_tag, auto a_tag, auto r_tag) {
        A0FusedMultiAggFastKernel<decltype(f_tag)::value, decltype(a_tag)::value,
                                  decltype(r_tag)::value><<<nblocks, kBlockThreads, 0, stream>>>(
            d_ads, ctx.aggs.num_aggs, ctx.aggs.global_filter, d_ie, ctx.d_active_rows,
            ctx.active_row_count, d_part, d_overflow);
    };
    if (has_filt && has_agg) {
        if (use16) launch(std::true_type{}, std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::true_type{}, std::false_type{});
    } else if (has_filt) {
        if (use16) launch(std::true_type{}, std::false_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (use16) launch(std::false_type{}, std::true_type{}, std::true_type{});
        else launch(std::false_type{}, std::true_type{}, std::false_type{});
    }
    return true;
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

// Dynamic-slot (64/128/256) write-once SMEM combiner helpers for Fast16 inline multi-agg.
__device__ inline uint32_t Fast16CombSetupDyn(const GaggAggSet &aggs, uint32_t *s_slot,
                                              SmemWord64 *s_pool, uint16_t *s_agg_off) {
    const uint32_t tid = threadIdx.x;
    uint32_t wps = 0u;
    bool has_min_fixed = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(wps);
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], /*bypass_varchar_mm=*/true);
        wps += w;
        if (w > 0u && aggs.aggs[a].agg_op == TQEX_GAGG_OP_MIN &&
            !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) {
            has_min_fixed = true;
        }
    }
    uint32_t comb_slots = 0u;
    if (wps > 0u) {
        if (wps * 256u <= kAggCombPoolWords) comb_slots = 256u;
        else if (wps * 128u <= kAggCombPoolWords) comb_slots = 128u;
        else if (wps * 64u <= kAggCombPoolWords) comb_slots = 64u;
    }
    if (comb_slots == 0u) {
        __syncthreads();
        return 0u;
    }
    const uint32_t total_words = comb_slots * wps;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    if (tid < comb_slots) s_slot[tid] = kEmptyRowId;
    __syncthreads();
    if (has_min_fixed) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                if (tid < comb_slots) s_pool[base + tid].u = 0xFFFFFFFFFFFFFFFFULL;
            }
        }
        __syncthreads();
    }
    return comb_slots;
}

__device__ __forceinline__ uint32_t Fast16CombLookupDyn(uint32_t *s_slot, uint32_t comb_slots,
                                                        uint32_t slot) {
    const uint32_t shift = (comb_slots >= 256u) ? 8u : ((comb_slots >= 128u) ? 7u : 6u);
    const uint32_t cs = (slot ^ (slot >> shift)) & (comb_slots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    return (cur == slot) ? cs : comb_slots;
}

__device__ inline void Fast16CombAccumInlineScalarDyn(
    const GaggAggDesc &ad, const AggSoaPtrs &p, uint8_t dtype, uint64_t raw, uint32_t cs,
    uint32_t comb_slots, SmemWord64 *s_pool, uint16_t agg_off, uint32_t slot) {
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    const uint32_t base = hit ? (static_cast<uint32_t>(agg_off) * comb_slots) : 0u;
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = tqex_expr_inline::InlineScalarToI128(dtype, raw);
        if (hit) {
            AtomicAddI128Checked(&s_pool[base + cs].u,
                                 &s_pool[base + comb_slots + cs].u,
                                 &s_pool[base + 2u * comb_slots + cs].u, v);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * comb_slots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
            }
        } else {
            AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        }
        break;
    }
    case TQEX_GAGG_OP_SUM_F64: {
        const double x = tqex_expr_inline::InlineScalarToDouble(dtype, raw);
        if (hit) {
            AtomicAddF64(&s_pool[base + cs].d, x);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + comb_slots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
            }
        } else {
            AtomicAddF64(&p.f64_a[slot], x);
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    }
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = tqex_expr_inline::InlineScalarToI128(dtype, raw);
            if (hit) {
                AtomicAddI128Checked(&s_pool[base + cs].u,
                                     &s_pool[base + comb_slots + cs].u,
                                     &s_pool[base + 2u * comb_slots + cs].u, v);
                AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        } else {
            const double x = tqex_expr_inline::InlineScalarToDouble(dtype, raw);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const uint64_t ok = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(dtype, raw);
        uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
        uint64_t *cnt_ptr = hit ? &s_pool[base + comb_slots + cs].u : &p.u64_b[slot];
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
        if (ad.agg_op == TQEX_GAGG_OP_MIN) {
            if (ok < cur) AtomicMinU64(val_ptr, ok);
        } else {
            if (ok > cur) AtomicMaxU64(val_ptr, ok);
        }
        if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
            AtomicAddU64(cnt_ptr, 1ULL);
        }
        break;
    }
    default:
        break;
    }
}

__device__ inline void Fast16CombFlushRegSingleDyn(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const RegCoalPlan &rp, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, uint32_t comb_slots, uint32_t slot,
    uint64_t &cstar_run, RegCoalSlot &s0) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL) return;
    const uint32_t cs =
        (comb_slots != 0u) ? Fast16CombLookupDyn(s_slot, comb_slots, slot) : 0u;
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    if (hit) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u && s0.cnt != 0ULL) {
            const uint32_t a0 = rp.coal_idx[0];
            const GaggAggDesc &ad = aggs.aggs[a0];
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a0]) * comb_slots;
            if (ad.agg_op == TQEX_GAGG_OP_COUNT) {
                AtomicAddU64(&s_pool[base + cs].u, s0.cnt);
            } else if (ad.agg_op == TQEX_GAGG_OP_SUM_I128 ||
                       (ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg != 0u)) {
                AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                                     &s_pool[base + 2u * comb_slots + cs].u,
                                     tqex_semantics::SignedI128{s0.a.u, s0.hi});
                if (ad.agg_op == TQEX_GAGG_OP_SUM_I128) {
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + 3u * comb_slots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, s0.cnt);
                }
            } else {
                AtomicAddF64(&s_pool[base + cs].d, s0.a.d);
                if (ad.agg_op == TQEX_GAGG_OP_SUM_F64) {
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + comb_slots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddU64(&s_pool[base + comb_slots + cs].u, s0.cnt);
                }
            }
            s0.a.u = 0ULL;
            s0.hi = 0LL;
            s0.cnt = 0ULL;
        }
    } else {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[slot], cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSoa(aggs.aggs[a0], slot_soa.ptrs[a0], slot, s0);
        }
    }
}

__device__ inline void Fast16CombAccumDirectMaskDyn(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, uint32_t comb_slots, uint32_t slot,
    uint32_t row) {
    const uint32_t cs =
        (comb_slots != 0u) ? Fast16CombLookupDyn(s_slot, comb_slots, slot) : 0u;
    const bool hit = (comb_slots != 0u && cs < comb_slots);
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = hit ? (static_cast<uint32_t>(s_agg_off[a]) * comb_slots) : 0u;
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            continue;
        }
        if (!ColRowValidFixed(ad.val_col, row)) continue;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT:
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            break;
        case TQEX_GAGG_OP_SUM_I128: {
            const auto v = LoadNumericAsI128Fixed(ad.val_col, row);
            if (hit) {
                AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                                     &s_pool[base + 2u * comb_slots + cs].u, v);
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + 3u * comb_slots + cs].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
                }
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_SUM_F64: {
            const double x = LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + comb_slots + cs].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
                }
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = LoadNumericAsI128Fixed(ad.val_col, row);
                if (hit) {
                    AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u,
                                         &s_pool[base + 2u * comb_slots + cs].u, v);
                    AtomicAddU64(&s_pool[base + 3u * comb_slots + cs].u, 1ULL);
                } else {
                    AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            } else {
                const double x = LoadNumericAsDoubleFixed(ad.val_col, row);
                if (hit) {
                    AtomicAddF64(&s_pool[base + cs].d, x);
                    AtomicAddU64(&s_pool[base + comb_slots + cs].u, 1ULL);
                } else {
                    AtomicAddF64(&p.f64_a[slot], x);
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const uint64_t ok = EncodeTotalOrderKey64Fixed(ad.val_col, row);
            uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
            uint64_t *cnt_ptr = hit ? &s_pool[base + comb_slots + cs].u : &p.u64_b[slot];
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
            if (ad.agg_op == TQEX_GAGG_OP_MIN) {
                if (ok < cur) AtomicMinU64(val_ptr, ok);
            } else {
                if (ok > cur) AtomicMaxU64(val_ptr, ok);
            }
            if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
                AtomicAddU64(cnt_ptr, 1ULL);
            }
            break;
        }
        default:
            break;
        }
    }
}

__device__ inline void Fast16CombFlushToSoaDyn(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const uint32_t *s_slot,
    const SmemWord64 *s_pool, const uint16_t *s_agg_off, uint32_t comb_slots,
    const uint32_t *d_need_grow) {
    if (comb_slots == 0u) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    const uint32_t cs = threadIdx.x;
    if (cs >= comb_slots) return;
    const uint32_t sl = s_slot[cs];
    if (sl == kEmptyRowId) return;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT || IsVarcharMinMaxAgg(ad)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT: {
            const uint64_t cnt = s_pool[base + cs].u;
            if (cnt != 0ULL) AtomicAddU64(&p.u64_a[sl], cnt);
            break;
        }
        case TQEX_GAGG_OP_SUM_I128: {
            const uint64_t cnt = s_pool[base + 3u * comb_slots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t lo = s_pool[base + cs].u;
                const uint64_t hi_u = s_pool[base + comb_slots + cs].u;
                const uint64_t ext = s_pool[base + 2u * comb_slots + cs].u;
                AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                     tqex_semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[sl], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_SUM_F64: {
            const uint64_t cnt = s_pool[base + comb_slots + cs].u;
            if (cnt != 0ULL) {
                AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[sl], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const uint64_t cnt = s_pool[base + 3u * comb_slots + cs].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cs].u;
                    const uint64_t hi_u = s_pool[base + comb_slots + cs].u;
                    const uint64_t ext = s_pool[base + 2u * comb_slots + cs].u;
                    AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                         tqex_semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                    AtomicAddU64(&p.u64_d[sl], cnt);
                }
            } else {
                const uint64_t cnt = s_pool[base + comb_slots + cs].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    AtomicAddU64(&p.u64_b[sl], cnt);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const uint64_t cnt = s_pool[base + comb_slots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t ok = s_pool[base + cs].u;
                if (ad.agg_op == TQEX_GAGG_OP_MIN) AtomicMinU64(&p.u64_a[sl], ok);
                else AtomicMaxU64(&p.u64_a[sl], ok);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[sl], 1ULL);
                }
            }
            break;
        }
        default:
            break;
        }
    }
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

template <bool kInlineFilter, bool kInlineKeyOrAgg, bool k16Regs>
__launch_bounds__(256, 2)
__global__ void A4InsertInline64MultiAggFusedFast16Kernel(
    GaggDeviceCol key0, GaggDeviceCol key1, const GaggAggSet *__restrict__ d_aggs,
    const GaggInlineAggExprSet *__restrict__ d_inline_exprs, uint8_t is_pair32,
    uint8_t allow_null_key, const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *__restrict__ d_need_grow, uint32_t *__restrict__ d_overflow) {
    constexpr uint32_t kAggCacheSlots =
        kInlineKeyOrAgg
            ? (kInlineFilter ? kFastAggSmemCacheMaxWithFilt : kFastAggSmemCacheMaxNoFilt)
            : 1u;
    __shared__ uint32_t s_comb_slot[kFast16CombMaxSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, CompactInlineProgSmem, EmptyCompactProgSmem> s_filt;
    __shared__ std::conditional_t<kInlineKeyOrAgg, CompactInlineProgSmem, EmptyCompactProgSmem> s_key;
    __shared__ std::conditional_t<kInlineKeyOrAgg, CompactInlineProgSmem, EmptyCompactProgSmem>
        s_agg[kAggCacheSlots];
    __shared__ int8_t s_agg_slot[TQEX_GROUPED_AGG_MAX_AGGS];

    const GaggAggSet &aggs = *d_aggs;
    const AggSoaSet &slot_soa = *d_slot_soa;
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
        while (am != 0u && cached_cnt < kAggCacheSlots) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
            am &= (am - 1u);
            if (tid == 0u) s_agg_slot[a] = static_cast<int8_t>(cached_cnt);
            LoadCompactInlineProgToShared(d_inline_exprs->agg_progs[a], s_agg[cached_cnt]);
            ++cached_cnt;
        }
    }
    if (tid == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const uint32_t comb_slots = Fast16CombSetupDyn(aggs, s_comb_slot, s_comb_pool, s_agg_off);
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
            const auto fres = EvalFastCompactProgSmem<k16Regs>(s_filt, r);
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
                const auto kres = EvalFastCompactProgSmem<k16Regs>(s_key, r);
                if (kres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (kres.valid == 0u) {
                    key_is_null = true;
                } else {
                    key = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(s_key.output_dtype,
                                                                               kres.val);
                }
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
                Fast16CombFlushRegSingleDyn(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                            s_agg_off, comb_slots, prev_slot, prev_cstar_run, s0);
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
            Fast16CombAccumDirectMaskDyn(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                         s_agg_off, comb_slots, matched, r);
        }
        if constexpr (kInlineKeyOrAgg) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    (comb_slots != 0u) ? Fast16CombLookupDyn(s_comb_slot, comb_slots, matched) : 0u;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const int8_t cslot = s_agg_slot[a];
                    const CompactInlineProgSmem &sp = s_agg[static_cast<uint32_t>(cslot)];
                    const auto ares = EvalFastCompactProgSmem<k16Regs>(sp, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        Fast16CombAccumInlineScalarDyn(aggs.aggs[a], slot_soa.ptrs[a],
                                                       sp.output_dtype, ares.val, cs, comb_slots,
                                                       s_comb_pool, s_agg_off[a], matched);
                    }
                }
                if (agg_ovf) { aborted = true; break; }
            }
        }
    }

    if (!aborted && has_prev) {
        Fast16CombFlushRegSingleDyn(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                    comb_slots, prev_slot, prev_cstar_run, s0);
    }
    Fast16CombFlushToSoaDyn(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_slots,
                            d_need_grow);
}

inline int32_t TryRunA4Inline64MultiAggFusedFast16(
    const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
    TqexGroupAggResultDesc *result, int32_t device_id, ScratchBudgetTracker &tracker,
    uint8_t max_fast_mode, const TinyAluA4Plan *tiny_a4_or_null = nullptr) {
    const bool use_tiny = (tiny_a4_or_null != nullptr);
    if ((!use_tiny && max_fast_mode == 0u) || ctx.has_any_distinct || ctx.has_any_var ||
        ctx.d_inline_exprs == nullptr || ctx.keys.num_keys == 0u || ctx.keys.num_keys > 2u ||
        ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kFusedMultiAggMaxAggrs) {
        return TQEX_GAGG_ERR_UNSUPPORTED;
    }
    // Verify all active inline programs fit our compact SMEM cache (zero raw fallback code bloat).
    const uint32_t max_agg_slots =
        ctx.has_inline_filter ? kFastAggSmemCacheMaxWithFilt : kFastAggSmemCacheMaxNoFilt;
    if (!use_tiny) {
        if (ctx.has_inline_filter && ctx.inline_exprs.filter_prog.num_inputs > kFastCompactMaxInputs) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if ((ctx.inline_exprs.inline_key_mask & 1u) != 0u &&
            ctx.inline_exprs.key_progs[0].num_inputs > kFastCompactMaxInputs) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
    }
    uint32_t inline_agg_cnt = 0u;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        const bool is_ia = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (is_ia && !use_tiny) {
            ++inline_agg_cnt;
            if (inline_agg_cnt > max_agg_slots ||
                ctx.inline_exprs.agg_progs[a].num_inputs > kFastCompactMaxInputs) {
                return TQEX_GAGG_ERR_UNSUPPORTED;
            }
        }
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

    const size_t stage_bytes =
        AlignUp(sizeof(uint32_t) * 4u) +
        std::max<size_t>(AlignUp(sizeof(GaggAggSet)), use_tiny ? AlignUp(sizeof(TinyAluA4Plan)) : 0u) +
        AlignUp(sizeof(AggSoaSet));
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST,
                                                   std::max<size_t>(4096u, stage_bytes), device_id);
    if (!sc || !sc.Ensure(std::max<size_t>(4096u, stage_bytes), 4096u, device_id)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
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

    BumpAlloc meta_ba(sc.d_base(), sc.d_cap());
    auto *flags = meta_ba.Alloc<uint32_t>(4u);
    auto *d_slot_soa_dev = meta_ba.Alloc<AggSoaSet>(1u);
    GaggAggSet *d_aggs_dev = use_tiny ? nullptr : meta_ba.Alloc<GaggAggSet>(1u);
    TinyAluA4Plan *d_tiny_dev = use_tiny ? meta_ba.Alloc<TinyAluA4Plan>(1u) : nullptr;
    if (!flags || !d_slot_soa_dev || (use_tiny ? (d_tiny_dev == nullptr) : (d_aggs_dev == nullptr))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (use_tiny) {
        if (!StageH2DAsync(d_tiny_dev, tiny_a4_or_null, sizeof(TinyAluA4Plan), stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    } else if (!StageH2DAsync(d_aggs_dev, &ctx.aggs, sizeof(GaggAggSet), stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t extra_slots = allow_null_key ? 2u : 1u;
    const bool has_filt = ctx.has_inline_filter;
    const bool has_ekey_or_eagg = (ctx.has_inline_key_expr || ctx.has_inline_agg_expr);
    const bool use16 = (max_fast_mode == 2u);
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
        if (!StageH2DAsync(d_slot_soa_dev, &slot_soa, sizeof(AggSoaSet), stream) ||
            HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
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

        if (use_tiny) {
            LaunchA4TinyAluInline64Kernel(
                stream, igrid, *tiny_a4_or_null, d_tiny_dev, ctx.aggs.global_filter, d_act_rows, n,
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), d_slot_soa_dev, ht_cap,
                max_probe, &flags[0], &flags[2]);
        } else {
            auto launch = [&](auto f_tag, auto ka_tag, auto r_tag) {
                A4InsertInline64MultiAggFusedFast16Kernel<decltype(f_tag)::value,
                                                          decltype(ka_tag)::value,
                                                          decltype(r_tag)::value>
                    <<<igrid, kBlockThreads, 0, stream>>>(
                        key0, key1, d_aggs_dev, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), d_slot_soa_dev,
                        ht_cap, max_probe, &flags[0], &flags[2]);
            };
            if (has_filt && has_ekey_or_eagg) {
                if (use16) launch(std::true_type{}, std::true_type{}, std::true_type{});
                else launch(std::true_type{}, std::true_type{}, std::false_type{});
            } else if (has_filt) {
                if (use16) launch(std::true_type{}, std::false_type{}, std::true_type{});
                else launch(std::true_type{}, std::false_type{}, std::false_type{});
            } else {
                if (use16) launch(std::false_type{}, std::true_type{}, std::true_type{});
                else launch(std::false_type{}, std::true_type{}, std::false_type{});
            }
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
