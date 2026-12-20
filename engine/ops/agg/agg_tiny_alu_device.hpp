// SPDX-License-Identifier: Apache-2.0
// Device-only Tiny ALU/Filter inline expression evaluator helpers (no __global__ kernels).
#pragma once

#include "ops/agg/agg_tiny_alu_types.hpp"

namespace tenzza::agg {

__device__ __forceinline__ bool TinyCheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    const int64_t lo = static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
    out = lo; return __mul64hi(a, b) == (lo >> 63);
}

__device__ __forceinline__ int64_t TinyFastSignedDiv64(int64_t n, const TinyMagicDiv64 &m) {
    if ((m.flags & 4u) != 0u) return n;
    if ((m.flags & 2u) != 0u) {
        const uint64_t bias = static_cast<uint64_t>(n >> 63) >> (64u - m.shift);
        return static_cast<int64_t>(static_cast<uint64_t>(n) + bias) >> m.shift;
    }
    int64_t q = __mul64hi(n, static_cast<int64_t>(m.magic));
    if ((m.flags & 1u) != 0u) q = static_cast<int64_t>(static_cast<uint64_t>(q) + static_cast<uint64_t>(n));
    q >>= m.shift;
    return q + static_cast<int64_t>(static_cast<uint64_t>(q) >> 63u);
}

// Markstein exact IEEE-754 RN-even division by normal constant b (odd mantissa < 2^49)
// for normal bounded dividend a (0 or 1e-100 <= |a| <= 1e100): zero fdiv, zero CALL.
__device__ __forceinline__ double TinyFastF64DivK(double a, double b, double r_hi) {
    const double q0 = a * r_hi;
    if (a == 0.0 || !IsFiniteF64(q0)) return q0;
    return fma(fma(-q0, b, a), r_hi, q0);
}

__device__ __forceinline__ uint64_t TinySelReg(uint8_t i, uint64_t r0, uint64_t r1, uint64_t r2,
                                               uint64_t r3, uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7) {
    const uint64_t a01 = ((i & 1u) != 0u) ? r1 : r0, a23 = ((i & 1u) != 0u) ? r3 : r2;
    const uint64_t a45 = ((i & 1u) != 0u) ? r5 : r4, a67 = ((i & 1u) != 0u) ? r7 : r6;
    const uint64_t a03 = ((i & 2u) != 0u) ? a23 : a01, a47 = ((i & 2u) != 0u) ? a67 : a45;
    return ((i & 4u) != 0u) ? a47 : a03;
}

__device__ __forceinline__ void TinyWriteReg(uint8_t dst, uint64_t v, uint64_t &r0, uint64_t &r1,
                                             uint64_t &r2, uint64_t &r3, uint64_t &r4, uint64_t &r5,
                                             uint64_t &r6, uint64_t &r7) {
    if (dst == 0u) r0 = v; if (dst == 1u) r1 = v; if (dst == 2u) r2 = v; if (dst == 3u) r3 = v;
    if (dst == 4u) r4 = v; if (dst == 5u) r5 = v; if (dst == 6u) r6 = v; if (dst == 7u) r7 = v;
}

__device__ __forceinline__ bool TinyLoadCol(const void *data, const void *valid, uint8_t tag,
                                            uint64_t row, uint64_t &val_out) {
    if (tag >= 16u) {
        const bool ok = (tag < 32u)
                            ? ((((static_cast<const uint64_t *>(valid)[row >> 6u]) >> (row & 63u)) & 1ULL) != 0ULL)
                            : (static_cast<const uint8_t *>(valid)[row] != 0u);
        if (!ok) { val_out = 0ULL; return false; }
    }
    switch (tag & 15u) {
    case TENZZA_DTYPE_I8:  val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(data)[row])); return true;
    case TENZZA_DTYPE_I16: val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(data)[row])); return true;
    case TENZZA_DTYPE_I32: val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[row])); return true;
    case TENZZA_DTYPE_I64: val_out = static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]); return true;
    case TENZZA_DTYPE_U8:  val_out = static_cast<const uint8_t *>(data)[row]; return true;
    case TENZZA_DTYPE_U16: val_out = static_cast<const uint16_t *>(data)[row]; return true;
    case TENZZA_DTYPE_U32: val_out = static_cast<const uint32_t *>(data)[row]; return true;
    case TENZZA_DTYPE_U64: val_out = static_cast<const uint64_t *>(data)[row]; return true;
    case TENZZA_DTYPE_F32: val_out = tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(data)[row]); return true;
    case TENZZA_DTYPE_F64: val_out = tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(data)[row]); return true;
    default:           val_out = (static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL; return true;
    }
}

__device__ __forceinline__ void CopyTinyProgToShared(const TinyAluProg *src, TinyAluProg &dst) {
    const auto *s4 = reinterpret_cast<const uint4 *>(src);
    auto *d4 = reinterpret_cast<uint4 *>(&dst);
    constexpr uint32_t kW = static_cast<uint32_t>(sizeof(TinyAluProg) / sizeof(uint4));
    for (uint32_t i = threadIdx.x; i < kW; i += blockDim.x) d4[i] = s4[i];
}

// Register mux/demux hoisted ONCE outside opcode switch: compact, 0 external CALL, 0 STL.
__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalTinyAluProg(
    const TinyAluProg &sp, uint64_t row) {
    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL, r4 = 0ULL, r5 = 0ULL, r6 = 0ULL, r7 = 0ULL;
    uint32_t vmask = 0u, emask = 0u;
    const uint16_t ni = sp.num_instrs;
    for (uint16_t pc = 0u; pc < ni; ++pc) {
        const TinyAluInstr ins = sp.instrs[pc];
        const uint8_t dst = ins.dst, s0 = ins.s0, s1 = ins.s1, s2 = ins.s2;
        const uint64_t a = TinySelReg(s0, r0, r1, r2, r3, r4, r5, r6, r7);
        const uint64_t b = TinySelReg(s1, r0, r1, r2, r3, r4, r5, r6, r7);
        const bool va = ((vmask >> s0) & 1u) != 0u, vb = ((vmask >> s1) & 1u) != 0u;
        uint64_t res = 0ULL; bool rv = false, ovf = false; uint8_t chosen = 0u;
        switch (ins.op) {
        case TINY_COL:   rv = TinyLoadCol(sp.cols[s0].data, sp.cols[s0].valid, s1, row, res); break;
        case TINY_CONST: res = ins.imm; rv = (ins.aux != 0u); break;
        case TINY_MOV:   res = a; rv = va; break;
        case TINY_ADD_S: case TINY_SUB_S: case TINY_MUL_S:
            if (va && vb) {
                const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
                int64_t sr = 0LL; bool ok = true;
                if (ins.aux >= 1u && ins.aux <= 3u) {
                    sr = (ins.op == TINY_ADD_S) ? (sa + sb) : ((ins.op == TINY_SUB_S) ? (sa - sb) : (sa * sb));
                    const int64_t lo = (ins.aux == 1u) ? INT32_MIN : ((ins.aux == 2u) ? INT16_MIN : INT8_MIN);
                    const int64_t hi = (ins.aux == 1u) ? INT32_MAX : ((ins.aux == 2u) ? INT16_MAX : INT8_MAX);
                    ok = (sr >= lo && sr <= hi);
                } else {
                    ok = (ins.op == TINY_ADD_S) ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, sr)
                         : ((ins.op == TINY_SUB_S) ? tenzza::runtime::semantics::CheckedSubI64(sa, sb, sr) : TinyCheckedMulI64(sa, sb, sr));
                    if (ok && ins.aux == 4u) { const int64_t ma = static_cast<int64_t>(ins.imm); ok = (sr >= -ma && sr <= ma); }
                }
                if (ok) { res = static_cast<uint64_t>(sr); rv = true; } else ovf = true;
            } break;
        case TINY_F64_ARITH:
            if (va && vb) {
                const double da = tenzza::runtime::semantics::BitsToDouble(a), db = tenzza::runtime::semantics::BitsToDouble(b);
                res = tenzza::runtime::semantics::DoubleToBits((ins.aux == 0u) ? (da + db) : ((ins.aux == 1u) ? (da - db) : (da * db))); rv = true;
            } break;
        case TINY_F64_DIV_K:
            if (va && vb) {
                const double q = TinyFastF64DivK(tenzza::runtime::semantics::BitsToDouble(a), tenzza::runtime::semantics::BitsToDouble(sp.divs[ins.aux].d), tenzza::runtime::semantics::BitsToDouble(ins.imm));
                res = tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::semantics::CanonicalizeF64(q)); rv = true;
            } break;
        case TINY_SDIV_K: case TINY_SMOD_K:
            if (va) {
                const int64_t n = static_cast<int64_t>(a), q = TinyFastSignedDiv64(n, sp.divs[ins.aux]);
                res = static_cast<uint64_t>((ins.op == TINY_SDIV_K) ? q : (n - q * static_cast<int64_t>(sp.divs[ins.aux].d))); rv = true;
            } break;
        case TINY_CMP_S: case TINY_CMP_U: case TINY_CMP_F64:
            if (va && vb) {
                uint64_t ua = a, ub = b;
                if (ins.op == TINY_CMP_S) { ua ^= (1ULL << 63u); ub ^= (1ULL << 63u); }
                else if (ins.op == TINY_CMP_F64) {
                    ua = tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(ua));
                    ub = tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(ub));
                }
                const bool cr = (ins.aux == 0u) ? (ua == ub) : ((ins.aux == 1u) ? (ua != ub)
                    : ((ins.aux == 2u) ? (ua < ub) : ((ins.aux == 3u) ? (ua <= ub) : ((ins.aux == 4u) ? (ua > ub) : (ua >= ub)))));
                res = cr ? 1ULL : 0ULL; rv = true;
            } break;
        case TINY_AND: case TINY_OR: {
            const bool a0 = a != 0ULL, a1 = b != 0ULL;
            const bool dom = (ins.op == TINY_AND) ? ((va && !a0) || (vb && !a1)) : ((va && a0) || (vb && a1));
            if (dom) { res = (ins.op == TINY_OR) ? 1ULL : 0ULL; rv = true; }
            else if (va && vb) { res = (ins.op == TINY_AND) ? 1ULL : 0ULL; rv = true; }
            break;
        }
        case TINY_NOT: res = (va && a == 0ULL) ? 1ULL : 0ULL; rv = va; break;
        case TINY_NULL_TEST: {
            const bool nz = a != 0ULL;
            const bool nr = (ins.aux == 0u) ? !va : ((ins.aux == 1u) ? va : ((ins.aux == 2u) ? (va && nz)
                            : ((ins.aux == 3u) ? (va && !nz) : ((ins.aux == 4u) ? !(va && nz) : !(va && !nz)))));
            res = nr ? 1ULL : 0ULL; rv = true; break;
        }
        case TINY_CASE: {
            const bool cond = va && (a != 0ULL); chosen = cond ? s1 : s2;
            res = cond ? b : TinySelReg(s2, r0, r1, r2, r3, r4, r5, r6, r7);
            rv = ((vmask >> chosen) & 1u) != 0u; break;
        }
        case TINY_COALESCE: chosen = va ? s0 : s1; res = va ? a : b; rv = va ? va : vb; break;
        case TINY_CAST_INT_DEC:
            if (va) {
                bool ok = (s1 == 0u || a <= static_cast<uint64_t>(INT64_MAX));
                int64_t sc = static_cast<int64_t>(a);
                if (ok && ins.imm != 1ULL) {
                    if (ins.imm == 0ULL) { ok = (sc == 0LL); sc = 0LL; }
                    else ok = TinyCheckedMulI64(sc, static_cast<int64_t>(ins.imm), sc);
                }
                const int64_t lim = static_cast<int64_t>(sp.divs[ins.aux].d);
                if (ok && sc > -lim && sc < lim) { res = static_cast<uint64_t>(sc); rv = true; }
                else if (s2 == 0u) ovf = true;
            } break;
        case TINY_CAST_DEC_F64:
            if (va) {
                const int64_t sv = static_cast<int64_t>(a); double dr = static_cast<double>(sv);
                if (s1 != 0u) {
                    const TinyMagicDiv64 &md = sp.divs[ins.aux]; int64_t q_i = 0LL, rem_i = sv;
                    if (sv < -(1LL << 53) || sv > (1LL << 53)) { q_i = TinyFastSignedDiv64(sv, md); rem_i = sv - q_i * static_cast<int64_t>(md.d); }
                    const double frac = TinyFastF64DivK(static_cast<double>(rem_i), static_cast<double>(md.d), tenzza::runtime::semantics::BitsToDouble(ins.imm));
                    dr = (q_i != 0LL) ? (static_cast<double>(q_i) + frac) : frac;
                }
                res = tenzza::runtime::semantics::DoubleToBits(dr); rv = true;
            } break;
        case TINY_CAST_TO_F64:
            if (va) {
                const double d = (ins.aux == 0u) ? static_cast<double>(static_cast<int64_t>(a))
                                 : ((ins.aux == 2u) ? static_cast<double>(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)))
                                    : ((ins.aux == 3u) ? tenzza::runtime::semantics::BitsToDouble(a) : static_cast<double>(a)));
                res = tenzza::runtime::semantics::DoubleToBits(d); rv = true;
            } break;
        case TINY_CAST_INT_CHK:
            if (va) {
                bool ok = true;
                if (ins.aux <= TENZZA_DTYPE_I64) {
                    const int64_t lo = tenzza::expr::SignedMinFor(ins.aux), hi = tenzza::expr::SignedMaxFor(ins.aux);
                    ok = (s1 != 0u) ? (static_cast<int64_t>(a) >= lo && static_cast<int64_t>(a) <= hi) : (a <= static_cast<uint64_t>(hi));
                } else ok = !(s1 != 0u && static_cast<int64_t>(a) < 0LL) && a <= tenzza::expr::UnsignedMaxFor(ins.aux);
                if (ok) { res = a; rv = true; } else ovf = true;
            } break;
        case TINY_UNARY_S:
            if (va) {
                if (ins.aux == 2u) { res = tenzza::runtime::semantics::DoubleToBits(-tenzza::runtime::semantics::BitsToDouble(a)); rv = true; }
                else if (ins.aux == 3u) { res = a & 0x7FFFFFFFFFFFFFFFULL; rv = true; }
                else {
                    const int64_t sv = static_cast<int64_t>(a);
                    if (ins.aux == 1u && sv >= 0LL) { res = a; rv = true; }
                    else if (sv == static_cast<int64_t>(ins.imm)) ovf = true;
                    else { res = static_cast<uint64_t>(0ULL - a); rv = true; }
                }
            } break;
        default: break;
        }
        TinyWriteReg(dst, res, r0, r1, r2, r3, r4, r5, r6, r7);
        if (rv) vmask |= (1u << dst); else vmask &= ~(1u << dst);
        if (ovf || emask != 0u) {
            const bool inh = ovf || (((ins.use_mask & 0x80u) != 0u)
                ? ((((emask >> s0) | (emask >> chosen)) & 1u) != 0u)
                : ((((ins.use_mask & 1u) != 0u) && (((emask >> s0) & 1u) != 0u)) ||
                   (((ins.use_mask & 2u) != 0u) && (((emask >> s1) & 1u) != 0u))));
            if (inh) emask |= (1u << dst); else emask &= ~(1u << dst);
        }
    }
    const uint8_t out_r = sp.output_reg;
    const bool ovf = ((emask >> out_r) & 1u) != 0u, ok = (((vmask >> out_r) & 1u) != 0u) && !ovf;
    return tenzza::expr::inlined::InlineEvalResult64{ok ? TinySelReg(out_r, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL,
                                                ok ? uint8_t{1u} : uint8_t{0u},
                                                ovf ? uint8_t{1u} : uint8_t{0u}, {0u, 0u}};
}

// ---------------------------------------------------------------------------
// A0 Ungrouped & A4 Inline64 Grouped Tiny ALU Multi-Agg Kernels (0 CALL, 0 STL)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void TinyAccumCompact(uint8_t op, uint8_t is_iavg, uint8_t dt,
                                                 uint64_t raw, uint64_t &u0, uint64_t &u1,
                                                 uint64_t &cnt, uint32_t &ovf_bit, uint32_t *d_ovf) {
    if (op == TENZZA_AGG_OP_COUNT) { u0 += 1ULL; return; }
    if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        const auto v = tenzza::expr::inlined::InlineScalarToI128(dt, raw);
        tenzza::runtime::semantics::SignedI128 next{};
        if (!tenzza::runtime::semantics::CheckedAddI128({u0, static_cast<int64_t>(u1)}, v, next) &&
            op == TENZZA_AGG_OP_SUM_I128) { ovf_bit = 1u; atomicOr(d_ovf, 1u); }
        u0 = next.lo; u1 = static_cast<uint64_t>(next.hi); cnt += 1ULL;
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        const double x = tenzza::expr::inlined::InlineScalarToDouble(dt, raw);
        u0 = tenzza::runtime::semantics::DoubleToBits((cnt == 0ULL) ? x : (tenzza::runtime::semantics::BitsToDouble(u0) + x)); cnt += 1ULL;
    } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
        const uint64_t ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt, raw);
        if (cnt == 0ULL || ((op == TENZZA_AGG_OP_MIN) ? (ok < u0) : (ok > u0))) u0 = ok;
        cnt += 1ULL;
    }
}

__device__ __forceinline__ void TinyCombinePartial(uint8_t op, uint8_t is_iavg, GaggPartialAggState &dst,
                                                   const GaggPartialAggState &src, uint32_t *d_ovf) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) { dst.u0 += src.u0; return; }
    if (src.u3 == 0ULL) return;
    if (dst.u3 == 0ULL) { dst = src; return; }
    if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        const int64_t ahi = static_cast<int64_t>(dst.u1), bhi = static_cast<int64_t>(src.u1);
        const bool ovf_in = (dst.u2 != ((ahi < 0) ? ~0ULL : 0ULL)) || (src.u2 != ((bhi < 0) ? ~0ULL : 0ULL));
        tenzza::runtime::semantics::SignedI128 next{};
        const bool ok = tenzza::runtime::semantics::CheckedAddI128({dst.u0, ahi}, {src.u0, bhi}, next);
        if (!ok && op == TENZZA_AGG_OP_SUM_I128) atomicOr(d_ovf, 1u);
        const uint64_t ext = (next.hi < 0) ? ~0ULL : 0ULL;
        dst.u0 = next.lo; dst.u1 = static_cast<uint64_t>(next.hi);
        dst.u2 = ((ovf_in || !ok) && op == TENZZA_AGG_OP_SUM_I128) ? (ext ^ 1ULL) : ext;
        dst.u3 += src.u3;
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { dst.d0 += src.d0; dst.u3 += src.u3; }
    else if (op == TENZZA_AGG_OP_MIN) { if (src.u0 < dst.u0) dst.u0 = src.u0; dst.u3 += src.u3; }
    else if (op == TENZZA_AGG_OP_MAX) { if (src.u0 > dst.u0) dst.u0 = src.u0; dst.u3 += src.u3; }
}

} // namespace tenzza::agg
