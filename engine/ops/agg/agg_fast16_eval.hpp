// SPDX-License-Identifier: Apache-2.0
// Zero-spill scalar-register (8-reg & 16-reg) pre-decoded inline E3 expression evaluator
// helpers (header-only device helpers, no __global__ kernels).
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/agg_tiny_alu_types.hpp"

namespace tenzza::agg {

inline constexpr uint32_t kFastCompactMaxInstrs = TENZZA_EXPR_MAX_INSTRUCTIONS; // 64
inline constexpr uint32_t kFastCompactMaxInputs = 12u;
inline constexpr uint32_t kFastAggSmemCacheMaxNoFilt = 4u;
inline constexpr uint32_t kFastAggSmemCacheMaxWithFilt = 3u;
inline constexpr uint32_t kFast16CombMaxSlots = 256u;

// Pre-decoded 16-byte instruction stored in SMEM:
//   - TENZZA_EOP_CONSTANT: imm holds final decoded 64-bit value, aux_flags holds valid (0/1).
//   - TENZZA_EOP_DECIMAL_{ADD,SUBTRACT,MULTIPLY}: imm holds pre-computed O(1) max_abs (int64_t).
//   - TENZZA_EOP_CAST / TRY_CAST: bit 7 of aux_flags = kLogicalCast, low 4 bits = aux_u8.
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
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_ADD:
    case TENZZA_EOP_SUBTRACT:
    case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE:
    case TENZZA_EOP_INT_DIV:
    case TENZZA_EOP_MOD:
    case TENZZA_EOP_DECIMAL_ADD:
    case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY:
    case TENZZA_EOP_DECIMAL_DIV:
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
    case TENZZA_EOP_EQUAL:
    case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR:
    case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_TRY_CAST:
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_COALESCE:
    case TENZZA_EOP_NULLIF:
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
    case TENZZA_EOP_BIT_AND:
    case TENZZA_EOP_BIT_OR:
    case TENZZA_EOP_BIT_XOR:
    case TENZZA_EOP_BIT_SHL:
    case TENZZA_EOP_BIT_SHR:
    case TENZZA_EOP_BIT_NOT:
        return true;
    default:
        return false;
    }
}

// Returns 1 if program runs in 8 scalar registers, 2 if 16 scalar registers, 0 if fallback needed.
__host__ __device__ inline uint8_t ClassifyFastInlineProgram(const TenzzaExprProgramDesc &prog) {
    if (prog.num_instructions == 0u || prog.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return 0u;
    if (prog.max_live_regs > 16u || prog.output_reg >= 16u) return 0u;
    uint8_t max_dst = prog.output_reg;
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        if (!IsFastInlineScalarOp(ins.opcode)) return 0u;
        if (ins.result_type > TENZZA_DTYPE_BOOL) return 0u;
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
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:  return 8u;
    default:            return 0u;
    }
}

__device__ __forceinline__ uint8_t ComputeFastColTag(const tenzza::expr::ExprDeviceCol &c) {
    if (c.dtype > TENZZA_DTYPE_BOOL) return 0xFFu;
    const uint8_t nw = NaturalFixedWidthForDType(c.dtype);
    if (nw == 0u) return 0xFFu;
    if (c.fixed_width != 0u && c.fixed_width != nw && c.dtype != TENZZA_DTYPE_F32 &&
        c.dtype != TENZZA_DTYPE_F64) {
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
        tenzza::expr::ExprDeviceCol tmp{};
        tmp.data = data;
        tmp.dtype = sp.col_dtype[idx];
        tmp.fixed_width = sp.col_fw[idx];
        const void *vp = sp.cols[idx].valid;
        tmp.has_nulls = (vp != nullptr) ? 1u : 0u;
        tmp.valid_is_u8 = (tag == 0xFEu) ? 1u : 0u;
        if (tmp.valid_is_u8 != 0u) tmp.valid_u8 = static_cast<const uint8_t *>(vp);
        else tmp.valid_bits = static_cast<const uint64_t *>(vp);
        tenzza::expr::LoadScalar64FromCol(tmp, row, val_out, valid_out);
        return;
    }

    switch (tag & 15u) {
    case TENZZA_DTYPE_I32:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[row]));
        return;
    case TENZZA_DTYPE_I64:
        val_out = static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]);
        return;
    case TENZZA_DTYPE_I16:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(data)[row]));
        return;
    case TENZZA_DTYPE_I8:
        val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(data)[row]));
        return;
    case TENZZA_DTYPE_U8:
        val_out = static_cast<uint64_t>(static_cast<const uint8_t *>(data)[row]);
        return;
    case TENZZA_DTYPE_U16:
        val_out = static_cast<uint64_t>(static_cast<const uint16_t *>(data)[row]);
        return;
    case TENZZA_DTYPE_U32:
        val_out = static_cast<uint64_t>(static_cast<const uint32_t *>(data)[row]);
        return;
    case TENZZA_DTYPE_U64:
        val_out = static_cast<const uint64_t *>(data)[row];
        return;
    case TENZZA_DTYPE_F32:
        val_out = tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(data)[row]);
        return;
    case TENZZA_DTYPE_F64:
        val_out = tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(data)[row]);
        return;
    case TENZZA_DTYPE_BOOL:
        val_out = (static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL;
        return;
    default:
        val_out = 0ULL;
        valid_out = false;
        return;
    }
}

__device__ __forceinline__ bool FastEvalCompare64(uint8_t op, uint8_t dt, uint64_t a, uint64_t b) {
    if (dt <= TENZZA_DTYPE_I64) {
        const int64_t sa = static_cast<int64_t>(a);
        const int64_t sb = static_cast<int64_t>(b);
        switch (op) {
        case TENZZA_EOP_EQUAL:                 return sa == sb;
        case TENZZA_EOP_NOT_EQUAL:             return sa != sb;
        case TENZZA_EOP_LESS_THAN:             return sa < sb;
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:    return sa <= sb;
        case TENZZA_EOP_GREATER_THAN:          return sa > sb;
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL: return sa >= sb;
        default:                             return false;
        }
    }
    if ((dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL) {
        switch (op) {
        case TENZZA_EOP_EQUAL:                 return a == b;
        case TENZZA_EOP_NOT_EQUAL:             return a != b;
        case TENZZA_EOP_LESS_THAN:             return a < b;
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:    return a <= b;
        case TENZZA_EOP_GREATER_THAN:          return a > b;
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL: return a >= b;
        default:                             return false;
        }
    }
    return tenzza::expr::EvalCompare64(op, dt, a, b);
}

// Pre-decoded zero-spill scalar-register evaluator operating directly on CompactInlineProgSmem.
// k16Regs = false keeps only 8 scalar 64-bit registers (16x 32-bit regs, zero .local memory).
template <bool k16Regs>
__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalFastCompactProgSmem(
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
        case TENZZA_EOP_COLUMN: {
            uint64_t val = 0ULL;
            bool v = false;
            LoadFastCompactCol(sp, s0, row, val, v);
            set_r(dst, val);
            set_v(dst, v);
            break;
        }
        case TENZZA_EOP_CONSTANT:
            set_r(dst, ins.imm);
            set_v(dst, ins.aux_flags != 0u);
            break;
        case TENZZA_EOP_REFERENCE:
            set_r(dst, get_r(s0));
            set_v(dst, get_v(s0));
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                int64_t res = 0LL;
                const int64_t sa = static_cast<int64_t>(get_r(s0));
                const int64_t sb = static_cast<int64_t>(get_r(s1));
                const bool ok =
                    (op == TENZZA_EOP_DECIMAL_ADD)
                        ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, res)
                        : ((op == TENZZA_EOP_DECIMAL_SUBTRACT)
                               ? tenzza::runtime::semantics::CheckedSubI64(sa, sb, res)
                               : tenzza::runtime::semantics::CheckedMulI64(sa, sb, res));
                const int64_t max_abs = static_cast<int64_t>(ins.imm);
                if (!ok || max_abs < 0LL || res < -max_abs || res > max_abs ||
                    (ins.dt == TENZZA_DTYPE_I32 && (res < INT32_MIN || res > INT32_MAX))) {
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
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else if (ins.dt == TENZZA_DTYPE_I32) {
                int32_t ir = 0;
                const int32_t ia = static_cast<int32_t>(static_cast<int64_t>(get_r(s0)));
                const int32_t ib = static_cast<int32_t>(static_cast<int64_t>(get_r(s1)));
                const bool ok =
                    (op == TENZZA_EOP_ADD)
                        ? tenzza::runtime::semantics::CheckedAddI32(ia, ib, ir)
                        : ((op == TENZZA_EOP_SUBTRACT)
                               ? tenzza::runtime::semantics::CheckedSubI32(ia, ib, ir)
                               : tenzza::runtime::semantics::CheckedMulI32(ia, ib, ir));
                if (!ok) {
                    overflow = true;
                    set_r(dst, 0ULL);
                    set_v(dst, false);
                } else {
                    set_r(dst, static_cast<uint64_t>(static_cast<int64_t>(ir)));
                    set_v(dst, true);
                }
            } else if (ins.dt == TENZZA_DTYPE_I64) {
                int64_t sr = 0LL;
                const int64_t sa = static_cast<int64_t>(get_r(s0));
                const int64_t sb = static_cast<int64_t>(get_r(s1));
                const bool ok =
                    (op == TENZZA_EOP_ADD)
                        ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, sr)
                        : ((op == TENZZA_EOP_SUBTRACT)
                               ? tenzza::runtime::semantics::CheckedSubI64(sa, sb, sr)
                               : tenzza::runtime::semantics::CheckedMulI64(sa, sb, sr));
                if (!ok) {
                    overflow = true;
                    set_r(dst, 0ULL);
                    set_v(dst, false);
                } else {
                    set_r(dst, static_cast<uint64_t>(sr));
                    set_v(dst, true);
                }
            } else if (ins.dt == TENZZA_DTYPE_F64) {
                const double da = tenzza::runtime::semantics::BitsToDouble(get_r(s0));
                const double db = tenzza::runtime::semantics::BitsToDouble(get_r(s1));
                const double dr = (op == TENZZA_EOP_ADD) ? (da + db)
                                                       : ((op == TENZZA_EOP_SUBTRACT) ? (da - db) : (da * db));
                set_r(dst, tenzza::runtime::semantics::DoubleToBits(dr));
                set_v(dst, true);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tenzza::expr::EvalArith64(op, ins.dt, s0_dt, s1_dt, ins.aux_flags,
                                       static_cast<int64_t>(ins.imm), get_r(s0), get_r(s1), res, rv,
                                       overflow);
                set_r(dst, res);
                set_v(dst, rv);
            }
            break;
        }
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
        case TENZZA_EOP_DECIMAL_DIV: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tenzza::expr::EvalArith64(op, ins.dt, s0_dt, s1_dt, ins.aux_flags,
                                       static_cast<int64_t>(ins.imm), get_r(s0), get_r(s1), res, rv,
                                       overflow);
                set_r(dst, res);
                set_v(dst, rv);
            }
            break;
        }
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalUnary64(op, ins.dt, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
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
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            bool eq = (!v0 && !v1);
            if (v0 && v1) {
                eq = FastEvalCompare64(TENZZA_EOP_EQUAL, s0_dt, get_r(s0), get_r(s1));
            }
            set_r(dst, ((op == TENZZA_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        }
        case TENZZA_EOP_AND: {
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
        case TENZZA_EOP_OR: {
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
        case TENZZA_EOP_NOT: {
            const bool av = get_v(s0);
            set_r(dst, (av && get_r(s0) == 0ULL) ? 1ULL : 0ULL);
            set_v(dst, av);
            break;
        }
        case TENZZA_EOP_IS_NULL:
            set_r(dst, get_v(s0) ? 0ULL : 1ULL);
            set_v(dst, true);
            break;
        case TENZZA_EOP_IS_NOT_NULL:
            set_r(dst, get_v(s0) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            set_r(dst, tenzza::expr::EvalIsBoolTest(op, get_r(s0), get_v(s0)));
            set_v(dst, true);
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else if ((ins.aux_flags & 0x80u) != 0u) {
                const auto r = tenzza::expr::cast::CastLogical64(
                    ins.imm, s0_dt, ins.dt, get_r(s0), op == TENZZA_EOP_TRY_CAST);
                set_r(dst, r.value);
                set_v(dst, r.valid != 0u);
                if (r.failed) overflow = true;
            } else if (op == TENZZA_EOP_TRY_CAST) {
                uint64_t res = 0ULL;
                bool tv = false;
                tenzza::expr::EvalTryCast64(s0_dt, ins.dt, ins.aux_flags & 0x7Fu, get_r(s0), res, tv);
                set_r(dst, res);
                set_v(dst, tv);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalCast64(s0_dt, ins.dt, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, !overflow);
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN: {
            chosen = (get_v(s0) && get_r(s0) != 0ULL) ? s1 : s2;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        }
        case TENZZA_EOP_COALESCE: {
            chosen = get_v(s0) ? s0 : s1;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        }
        case TENZZA_EOP_NULLIF: {
            bool is_null_out = !get_v(s0);
            if (!is_null_out && get_v(s1)) {
                is_null_out = FastEvalCompare64(TENZZA_EOP_EQUAL, ins.dt, get_r(s0), get_r(s1));
            }
            set_r(dst, is_null_out ? 0ULL : get_r(s0));
            set_v(dst, !is_null_out);
            break;
        }
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST: {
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
                    (op == TENZZA_EOP_GREATEST) ? TENZZA_EOP_GREATER_THAN : TENZZA_EOP_LESS_THAN;
                const bool take_s1 = FastEvalCompare64(cmp_op, ins.dt, get_r(s1), get_r(s0));
                set_r(dst, take_s1 ? get_r(s1) : get_r(s0));
                set_v(dst, true);
            }
            break;
        }
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tenzza::expr::EvalBitwiseOp64(op, ins.dt, get_r(s0), get_r(s1), res, ov);
                if (ov) overflow = true;
                set_r(dst, res);
                set_v(dst, !ov);
            }
            break;
        }
        case TENZZA_EOP_BIT_NOT: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tenzza::expr::EvalBitwiseOp64(op, ins.dt, get_r(s0), 0ULL, res, ov);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        default:
            break;
        }
        if (overflow || pending != 0u) {
            pending = tenzza::expr::PropagateRowError(pending, overflow, op, dst, s0, s1, s2, chosen);
        }
    }

    const uint8_t out_r = sp.output_reg;
    const bool ovf = ((pending >> out_r) & 1u) != 0u;
    const bool out_valid = get_v(out_r) && !ovf;
    tenzza::expr::inlined::InlineEvalResult64 out{};
    out.val = out_valid ? get_r(out_r) : 0ULL;
    out.valid = out_valid ? 1u : 0u;
    out.overflow = ovf ? 1u : 0u;
    return out;
}

// Fallback uncached evaluator (used only by fallback A0 kernels when a non-fast16 program is mixed).
template <bool k16Regs>
__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalFastInlineProgramRow(
    const TenzzaExprProgramDesc &prog, const tenzza::expr::ExprProgramMeta &meta,
    const tenzza::expr::ExprDeviceCol *inputs, uint64_t row) {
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
        const TenzzaExprInstr &ins = prog.instructions[pc];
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
        case TENZZA_EOP_COLUMN: {
            uint64_t val = 0ULL;
            bool v = false;
            tenzza::expr::LoadScalar64FromCol(inputs[s0], row, val, v);
            set_r(dst, val);
            set_v(dst, v);
            break;
        }
        case TENZZA_EOP_CONSTANT: {
            uint64_t val = 0ULL;
            bool v = false;
            tenzza::expr::EvalConstScalar64(ins, val, v);
            set_r(dst, val);
            set_v(dst, v);
            break;
        }
        case TENZZA_EOP_REFERENCE:
            set_r(dst, get_r(s0));
            set_v(dst, get_v(s0));
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL_DIV: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tenzza::expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64,
                                       get_r(s0), get_r(s1), res, rv, overflow);
                set_r(dst, res);
                set_v(dst, rv);
            }
            break;
        }
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalUnary64(op, ins.result_type, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                set_r(dst, FastEvalCompare64(op, s0_dt, get_r(s0), get_r(s1)) ? 1ULL : 0ULL);
                set_v(dst, true);
            }
            break;
        }
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            bool eq = (!v0 && !v1);
            if (v0 && v1) eq = FastEvalCompare64(TENZZA_EOP_EQUAL, s0_dt, get_r(s0), get_r(s1));
            set_r(dst, ((op == TENZZA_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        }
        case TENZZA_EOP_AND: {
            bool ov = false, oval = false;
            tenzza::runtime::semantics::SqlAnd(get_r(s0) != 0ULL, get_v(s0), get_r(s1) != 0ULL, get_v(s1), ov, oval);
            set_r(dst, ov ? 1ULL : 0ULL);
            set_v(dst, oval);
            break;
        }
        case TENZZA_EOP_OR: {
            bool ov = false, oval = false;
            tenzza::runtime::semantics::SqlOr(get_r(s0) != 0ULL, get_v(s0), get_r(s1) != 0ULL, get_v(s1), ov, oval);
            set_r(dst, ov ? 1ULL : 0ULL);
            set_v(dst, oval);
            break;
        }
        case TENZZA_EOP_NOT: {
            const bool av = get_v(s0);
            set_r(dst, (av && get_r(s0) == 0ULL) ? 1ULL : 0ULL);
            set_v(dst, av);
            break;
        }
        case TENZZA_EOP_IS_NULL:
            set_r(dst, get_v(s0) ? 0ULL : 1ULL);
            set_v(dst, true);
            break;
        case TENZZA_EOP_IS_NOT_NULL:
            set_r(dst, get_v(s0) ? 1ULL : 0ULL);
            set_v(dst, true);
            break;
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            set_r(dst, tenzza::expr::EvalIsBoolTest(op, get_r(s0), get_v(s0)));
            set_v(dst, true);
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else if ((ins.flags & tenzza::expr::cast::kLogicalCast) != 0u) {
                const auto r = tenzza::expr::cast::CastLogical64(
                    ins.imm_u64, s0_dt, ins.result_type, get_r(s0), op == TENZZA_EOP_TRY_CAST);
                set_r(dst, r.value);
                set_v(dst, r.valid != 0u);
                if (r.failed) overflow = true;
            } else if (op == TENZZA_EOP_TRY_CAST) {
                uint64_t res = 0ULL;
                bool tv = false;
                tenzza::expr::EvalTryCast64(s0_dt, ins.result_type, ins.aux_u8, get_r(s0), res, tv);
                set_r(dst, res);
                set_v(dst, tv);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalCast64(s0_dt, ins.result_type, get_r(s0), res, overflow);
                set_r(dst, res);
                set_v(dst, !overflow);
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN:
            chosen = (get_v(s0) && get_r(s0) != 0ULL) ? s1 : s2;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        case TENZZA_EOP_COALESCE:
            chosen = get_v(s0) ? s0 : s1;
            set_r(dst, get_r(chosen));
            set_v(dst, get_v(chosen));
            break;
        case TENZZA_EOP_NULLIF: {
            bool is_null_out = !get_v(s0);
            if (!is_null_out && get_v(s1)) {
                is_null_out = FastEvalCompare64(TENZZA_EOP_EQUAL, ins.result_type, get_r(s0), get_r(s1));
            }
            set_r(dst, is_null_out ? 0ULL : get_r(s0));
            set_v(dst, !is_null_out);
            break;
        }
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST: {
            const bool v0 = get_v(s0);
            const bool v1 = get_v(s1);
            if (!v0 && !v1) { set_r(dst, 0ULL); set_v(dst, false); }
            else if (v0 && !v1) { set_r(dst, get_r(s0)); set_v(dst, true); }
            else if (!v0 && v1) { set_r(dst, get_r(s1)); set_v(dst, true); }
            else {
                const uint8_t cmp_op =
                    (op == TENZZA_EOP_GREATEST) ? TENZZA_EOP_GREATER_THAN : TENZZA_EOP_LESS_THAN;
                const bool take_s1 = FastEvalCompare64(cmp_op, ins.result_type, get_r(s1), get_r(s0));
                set_r(dst, take_s1 ? get_r(s1) : get_r(s0));
                set_v(dst, true);
            }
            break;
        }
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR: {
            if (!get_v(s0) || !get_v(s1)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tenzza::expr::EvalBitwiseOp64(op, ins.result_type, get_r(s0), get_r(s1), res, ov);
                if (ov) overflow = true;
                set_r(dst, res);
                set_v(dst, !ov);
            }
            break;
        }
        case TENZZA_EOP_BIT_NOT: {
            if (!get_v(s0)) {
                set_r(dst, 0ULL);
                set_v(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool ov = false;
                tenzza::expr::EvalBitwiseOp64(op, ins.result_type, get_r(s0), 0ULL, res, ov);
                set_r(dst, res);
                set_v(dst, true);
            }
            break;
        }
        default:
            break;
        }
        if (overflow || pending != 0u) {
            pending = tenzza::expr::PropagateRowError(pending, overflow, op, dst, s0, s1, s2, chosen);
        }
    }

    const uint8_t out_r = prog.output_reg;
    const bool ovf = ((pending >> out_r) & 1u) != 0u;
    const bool out_valid = get_v(out_r) && !ovf;
    tenzza::expr::inlined::InlineEvalResult64 out{};
    out.val = out_valid ? get_r(out_r) : 0ULL;
    out.valid = out_valid ? 1u : 0u;
    out.overflow = ovf ? 1u : 0u;
    return out;
}

__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalInlineProgFastDispatch(
    uint8_t fast_mode, const TenzzaExprProgramDesc &prog, const tenzza::expr::ExprProgramMeta &meta,
    const tenzza::expr::ExprDeviceCol *inputs, uint64_t row) {
    if (fast_mode == 1u) return EvalFastInlineProgramRow<false>(prog, meta, inputs, row);
    if (fast_mode == 2u) return EvalFastInlineProgramRow<true>(prog, meta, inputs, row);
    return tenzza::expr::inlined::EvalFixedExprRow64Call(&prog, &meta, inputs, row);
}

__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalCompactInlineProg(
    const CompactInlineProgSmem &sp, const tenzza::expr::inlined::ExprInlineProgramRef &ref,
    uint64_t row) {
    if (sp.cached != 0u) {
        if (sp.fast_mode == 1u) return EvalFastCompactProgSmem<false>(sp, row);
        if (sp.fast_mode == 2u) return EvalFastCompactProgSmem<true>(sp, row);
    }
    return EvalInlineProgFastDispatch(sp.fast_mode, *ref.d_prog, *ref.d_meta, ref.d_inputs, row);
}

__device__ inline void LoadCompactInlineProgToShared(const tenzza::expr::inlined::ExprInlineProgramRef &ref,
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
            const TenzzaExprInstr &src = ref.d_prog->instructions[pc];
            FastCompactInstr fi{};
            fi.op = src.opcode;
            fi.dst = src.dst_reg;
            fi.s0 = src.src0_reg;
            fi.s1 = src.src1_reg;
            fi.s2 = src.src2_reg;
            fi.dt = src.result_type;
            fi.s01_dt = static_cast<uint8_t>((ref.d_meta->src0_dtype[pc] & 0x0Fu) |
                                             ((ref.d_meta->src1_dtype[pc] & 0x0Fu) << 4u));
            if (src.opcode == TENZZA_EOP_CONSTANT) {
                uint64_t cv = 0ULL;
                bool cval = false;
                tenzza::expr::EvalConstScalar64(src, cv, cval);
                fi.imm = cv;
                fi.aux_flags = cval ? 1u : 0u;
            } else if (src.opcode == TENZZA_EOP_DECIMAL_ADD ||
                       src.opcode == TENZZA_EOP_DECIMAL_SUBTRACT ||
                       src.opcode == TENZZA_EOP_DECIMAL_MULTIPLY) {
                const uint32_t w = tenzza::expr::ResolveDecimalWidth(
                    src.aux_u8, src.imm_i64, (src.result_type == TENZZA_DTYPE_I32) ? 9u : 18u);
                fi.imm = static_cast<uint64_t>(FastDecimalMaxAbsForWidth(w));
                fi.aux_flags = src.aux_u8;
            } else if (src.opcode == TENZZA_EOP_CAST || src.opcode == TENZZA_EOP_TRY_CAST) {
                fi.imm = src.imm_u64;
                fi.aux_flags = static_cast<uint8_t>(
                    (src.aux_u8 & 0x7Fu) |
                    (((src.flags & tenzza::expr::cast::kLogicalCast) != 0u) ? 0x80u : 0u));
            } else {
                fi.imm = src.imm_u64;
                fi.aux_flags = src.aux_u8;
            }
            dst.instrs[pc] = fi;
        }
        if (ref.num_inputs > 0u && ref.d_inputs != nullptr) {
            for (uint32_t c = tid; c < ref.num_inputs; c += bdim) {
                const tenzza::expr::ExprDeviceCol &in_c = ref.d_inputs[c];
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
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
        acc.u0 += 1ULL;
        return;
    }
    if (!ColRowValidFixed(ad.val_col, r)) return;
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT:
        acc.u0 += 1ULL;
        break;
    case TENZZA_AGG_OP_SUM_I128: {
        const auto v = LoadNumericAsI128Fixed(ad.val_col, r);
        tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
        tenzza::runtime::semantics::SignedI128 next{};
        if (!tenzza::runtime::semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
        acc.u0 = next.lo;
        acc.u1 = static_cast<uint64_t>(next.hi);
        acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        acc.u3 += 1ULL;
        break;
    }
    case TENZZA_AGG_OP_SUM_F64: {
        const double x = LoadNumericAsDoubleFixed(ad.val_col, r);
        acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        acc.u3 += 1ULL;
        break;
    }
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = LoadNumericAsI128Fixed(ad.val_col, r);
            tenzza::runtime::semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
            tenzza::runtime::semantics::SignedI128 next{};
            (void)tenzza::runtime::semantics::CheckedAddI128(cur, v, next);
            acc.u0 = next.lo;
            acc.u1 = static_cast<uint64_t>(next.hi);
            acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        } else {
            const double x = LoadNumericAsDoubleFixed(ad.val_col, r);
            acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        }
        acc.u3 += 1ULL;
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
        const uint64_t ok = EncodeTotalOrderKey64Fixed(ad.val_col, r);
        if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
        acc.u3 += 1ULL;
        break;
    }
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP: {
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

} // namespace tenzza::agg
