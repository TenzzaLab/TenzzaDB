// SPDX-License-Identifier: Apache-2.0
// Shared checked 128-bit DECIMAL(38,s) & compact VARCHAR slice helpers for GPU
// expression interpreters (E3 bytecode VM, fast register-cached kernels, and
// inline device evaluator). Keeps exact DuckDB 1.3.0 overflow, scale-shift,
// and SQL 3-valued NULL semantics across all 87 expression opcodes.
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and C++20/23 host.
#pragma once

#include "expr/expr_bytecode_vm.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_D128_HD __host__ __device__ __forceinline__
#else
#define TENZZA_D128_HD inline
#endif

namespace tenzza::expr::d128 {

// Checked 128-bit signed/decimal ADD, SUB, MUL with DECIMAL(width, s) range guard.
TENZZA_D128_HD void EvalDecimal128Arith(uint8_t opcode, uint8_t aux_u8,
                                        tenzza::runtime::semantics::SignedI128 a,
                                        tenzza::runtime::semantics::SignedI128 b,
                                        tenzza::runtime::semantics::SignedI128 &out,
                                        bool &overflow) {
    bool ok = false;
    const bool is_dec = (opcode == TENZZA_EOP_DECIMAL128_ADD || opcode == TENZZA_EOP_DECIMAL128_SUB ||
                         opcode == TENZZA_EOP_DECIMAL128_MUL || opcode == TENZZA_EOP_DECIMAL_ADD ||
                         opcode == TENZZA_EOP_DECIMAL_SUBTRACT ||
                         opcode == TENZZA_EOP_DECIMAL_MULTIPLY);
    if (opcode == TENZZA_EOP_ADD || opcode == TENZZA_EOP_DECIMAL128_ADD ||
        opcode == TENZZA_EOP_DECIMAL_ADD) {
        ok = tenzza::runtime::semantics::CheckedAddI128(a, b, out);
    } else if (opcode == TENZZA_EOP_SUBTRACT || opcode == TENZZA_EOP_DECIMAL128_SUB ||
               opcode == TENZZA_EOP_DECIMAL_SUBTRACT) {
        ok = tenzza::runtime::semantics::CheckedSubI128(a, b, out);
    } else if (opcode == TENZZA_EOP_MULTIPLY || opcode == TENZZA_EOP_DECIMAL128_MUL ||
               opcode == TENZZA_EOP_DECIMAL_MULTIPLY) {
        ok = tenzza::runtime::semantics::CheckedMulI128(a, b, out);
    }
    if (!ok) {
        overflow = true;
        out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        return;
    }
    if (is_dec) {
        const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : 38u;
        if (!tenzza::runtime::semantics::Decimal128FitsWidth(out, width)) {
            overflow = true;
            out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        }
    }
}

// Checked 128-bit DECIMAL(38,s) division with exact scale_shift and DuckDB div-by-zero -> NULL.
TENZZA_D128_HD void EvalDecimal128Div(uint8_t aux_u8, int64_t scale_shift,
                                      tenzza::runtime::semantics::SignedI128 a,
                                      tenzza::runtime::semantics::SignedI128 b,
                                      tenzza::runtime::semantics::SignedI128 &out, bool &out_valid,
                                      bool &overflow) {
    using tenzza::runtime::semantics::SignedI128;
    if (b.lo == 0ULL && b.hi == 0LL) {
        out = SignedI128{0ULL, 0LL};
        out_valid = false;
        return;
    }
    const bool neg = (a.hi < 0LL) != (b.hi < 0LL);
    uint64_t n_lo = a.lo;
    uint64_t n_hi = static_cast<uint64_t>(a.hi);
    if (a.hi < 0LL) {
        n_lo = 0ULL - a.lo;
        n_hi = ~static_cast<uint64_t>(a.hi) + ((n_lo == 0ULL) ? 1ULL : 0ULL);
    }
    uint64_t d_lo = b.lo;
    uint64_t d_hi = static_cast<uint64_t>(b.hi);
    if (b.hi < 0LL) {
        d_lo = 0ULL - b.lo;
        d_hi = ~static_cast<uint64_t>(b.hi) + ((d_lo == 0ULL) ? 1ULL : 0ULL);
    }
    if (scale_shift > 0LL) {
        if (scale_shift > 38LL) {
            if (n_lo != 0ULL || n_hi != 0ULL) {
                overflow = true;
                out = SignedI128{0ULL, 0LL};
                out_valid = false;
                return;
            }
            out = SignedI128{0ULL, 0LL};
            out_valid = true;
            return;
        }
        if ((n_hi >> 63u) != 0ULL) {
            overflow = true;
            out = SignedI128{0ULL, 0LL};
            out_valid = false;
            return;
        }
        uint64_t p_lo = 0ULL;
        uint64_t p_hi = 0ULL;
        tenzza::runtime::semantics::Pow10U128(static_cast<uint32_t>(scale_shift), p_lo, p_hi);
        SignedI128 scaled{0ULL, 0LL};
        if (!tenzza::runtime::semantics::CheckedMulI128(
                SignedI128{n_lo, static_cast<int64_t>(n_hi)},
                SignedI128{p_lo, static_cast<int64_t>(p_hi)}, scaled)) {
            overflow = true;
            out = SignedI128{0ULL, 0LL};
            out_valid = false;
            return;
        }
        n_lo = scaled.lo;
        n_hi = static_cast<uint64_t>(scaled.hi);
    } else if (scale_shift < 0LL) {
        const int64_t drop = -scale_shift;
        if (drop > 38LL || (d_hi >> 63u) != 0ULL) {
            out = SignedI128{0ULL, 0LL};
            out_valid = true;
            return;
        }
        uint64_t p_lo = 0ULL;
        uint64_t p_hi = 0ULL;
        tenzza::runtime::semantics::Pow10U128(static_cast<uint32_t>(drop), p_lo, p_hi);
        SignedI128 scaled{0ULL, 0LL};
        if (!tenzza::runtime::semantics::CheckedMulI128(
                SignedI128{d_lo, static_cast<int64_t>(d_hi)},
                SignedI128{p_lo, static_cast<int64_t>(p_hi)}, scaled)) {
            out = SignedI128{0ULL, 0LL};
            out_valid = true;
            return;
        }
        d_lo = scaled.lo;
        d_hi = static_cast<uint64_t>(scaled.hi);
    }
    uint64_t q_lo = 0ULL;
    uint64_t q_hi = 0ULL;
    uint64_t r_lo = 0ULL;
    uint64_t r_hi = 0ULL;
    tenzza::runtime::semantics::DivModU128(n_lo, n_hi, d_lo, d_hi, q_lo, q_hi, r_lo, r_hi);
    if ((q_hi >> 63u) != 0ULL) {
        overflow = true;
        out = SignedI128{0ULL, 0LL};
        out_valid = false;
        return;
    }
    SignedI128 res{q_lo, static_cast<int64_t>(q_hi)};
    if (neg && (q_lo != 0ULL || q_hi != 0ULL)) {
        if (!tenzza::runtime::semantics::CheckedNegI128(res, res)) {
            overflow = true;
            out = SignedI128{0ULL, 0LL};
            out_valid = false;
            return;
        }
    }
    const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : 38u;
    if (!tenzza::runtime::semantics::Decimal128FitsWidth(res, width)) {
        overflow = true;
        out = SignedI128{0ULL, 0LL};
        out_valid = false;
        return;
    }
    out = res;
    out_valid = true;
}

// Evaluates DECIMAL128_{ADD,SUB,MUL,DIV} over 64-bit register files using exact checked 128-bit
// intermediate math and explicit overflow reporting when the exact result exceeds 64-bit range.
TENZZA_D128_HD void EvalDecimal128ArithTo64(uint8_t opcode, uint8_t aux_u8, int64_t scale_shift,
                                            uint64_t raw_a, uint64_t raw_b, uint64_t &out_lo,
                                            bool &out_valid, bool &overflow) {
    using tenzza::runtime::semantics::MakeI128FromI64;
    using tenzza::runtime::semantics::SignedI128;
    const SignedI128 a = MakeI128FromI64(static_cast<int64_t>(raw_a));
    const SignedI128 b = MakeI128FromI64(static_cast<int64_t>(raw_b));
    SignedI128 res{0ULL, 0LL};
    bool local_ovf = false;
    bool local_valid = true;
    if (opcode == TENZZA_EOP_DECIMAL128_DIV) {
        EvalDecimal128Div(aux_u8, scale_shift, a, b, res, local_valid, local_ovf);
    } else {
        EvalDecimal128Arith(opcode, aux_u8, a, b, res, local_ovf);
        local_valid = !local_ovf;
    }
    if (local_ovf) {
        overflow = true;
        out_lo = 0ULL;
        out_valid = false;
        return;
    }
    if (!local_valid) {
        out_lo = 0ULL;
        out_valid = false;
        return;
    }
    const int64_t sign_ext = (static_cast<int64_t>(res.lo) < 0LL) ? -1LL : 0LL;
    if (res.hi != sign_ext) {
        overflow = true;
        out_lo = 0ULL;
        out_valid = false;
        return;
    }
    out_lo = res.lo;
    out_valid = true;
}

// Evaluates TENZZA_EOP_STRING_PRED_REF safely with optional null predicate buffer guard.
TENZZA_D128_HD void EvalStringPredRef64(const uint8_t *d_string_preds, uint8_t pred_idx,
                                        uint64_t total_rows, uint64_t row, uint64_t &out_val,
                                        bool &out_valid) {
    if (d_string_preds == nullptr) {
        out_val = 0ULL;
        out_valid = false;
        return;
    }
    const uint8_t raw = d_string_preds[static_cast<uint64_t>(pred_idx) * total_rows + row];
    out_val = (raw == 1u) ? 1ULL : 0ULL;
    out_valid = (raw < 2u);
}

// Packs a program constant-pool string literal slice into a 64-bit register ((offset << 32) | len).
TENZZA_D128_HD void EvalStringSliceLitPacked64(const TenzzaExprProgramDesc &prog,
                                               const TenzzaExprInstr &ins, uint64_t &out_packed,
                                               bool &out_valid) {
    if ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u ||
        ins.src0_reg >= prog.num_string_lits) {
        out_packed = 0ULL;
        out_valid = false;
        return;
    }
    const TenzzaExprStringLit &lit = prog.string_lits[ins.src0_reg];
    out_packed = (static_cast<uint64_t>(lit.offset) << 32u) | static_cast<uint64_t>(lit.length);
    out_valid = true;
}

// Evaluates TENZZA_EOP_STRING_SUBSTR over packed constant-pool string slices with exact DuckDB
// 1-indexed UTF-8 / raw-byte clamping semantics.
TENZZA_D128_HD void EvalStringSubstrPacked64(const TenzzaExprProgramDesc &prog,
                                             const tenzza::expr::ExprProgramMeta &meta, uint16_t pc,
                                             const TenzzaExprInstr &ins, uint64_t s0_packed,
                                             bool v0, uint64_t s1_val, bool v1, uint64_t s2_val,
                                             bool v2, uint64_t &out_packed, bool &out_valid) {
    const uint8_t mode = meta.substr_mode[pc];
    const bool use_rs = (mode & tenzza::expr::kSubstrModeRegStart) != 0u;
    const bool use_rl = (mode & tenzza::expr::kSubstrModeRegLen) != 0u;
    if (!v0 || (use_rs && !v1) || (use_rl && !v2)) {
        out_packed = 0ULL;
        out_valid = false;
        return;
    }
    const uint32_t off = static_cast<uint32_t>(s0_packed >> 32u);
    const uint32_t len = static_cast<uint32_t>(s0_packed & 0xFFFFFFFFULL);
    if (off > TENZZA_EXPR_CONST_STRING_POOL_BYTES ||
        len > TENZZA_EXPR_CONST_STRING_POOL_BYTES - off) {
        out_packed = 0ULL;
        out_valid = false;
        return;
    }
    const int64_t st = use_rs ? static_cast<int64_t>(s1_val) : ins.imm_i64;
    const bool to_end = !use_rl && (ins.imm_u64 == UINT64_MAX);
    const int64_t ln =
        use_rl ? static_cast<int64_t>(s2_val) : (to_end ? 0LL : static_cast<int64_t>(ins.imm_u64));
    const tenzza::expr::ExprStrSlice src{prog.string_pool + off, len, 0u};
    const tenzza::expr::ExprStrSlice res = tenzza::expr::EvalSubstringSlice(
        src, st, ln, to_end, (ins.flags & tenzza::expr::kInstrFlagUtf8) != 0u);
    const uint32_t new_off = (res.ptr != nullptr && res.ptr >= prog.string_pool)
                                 ? static_cast<uint32_t>(res.ptr - prog.string_pool)
                                 : off;
    out_packed = (static_cast<uint64_t>(new_off) << 32u) | static_cast<uint64_t>(res.len);
    out_valid = true;
}

} // namespace tenzza::expr::d128
