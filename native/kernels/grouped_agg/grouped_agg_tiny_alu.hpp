// SPDX-License-Identifier: Apache-2.0
// Zero-CALL, <=80-reg, L1-I-cache-resident Tiny ALU/Filter inline expression evaluator
// and fused A0 (ungrouped) / A4 (Inline64 grouped) multi-aggregate kernels.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {
namespace {

constexpr uint32_t kTinyMaxInstrs = 40u, kTinyMaxInputs = 8u, kTinyMaxDivs = 4u, kTinyMaxAggs = 4u;
constexpr uint32_t kTinyCombMaxSlots = 256u, kTinyCombPoolWords = 1536u;

enum TinyAluOp : uint8_t {
    TINY_COL = 0, TINY_CONST = 1, TINY_MOV = 2,
    TINY_ADD_S = 3, TINY_SUB_S = 4, TINY_MUL_S = 5, TINY_F64_ARITH = 6,
    TINY_F64_DIV_K = 7, TINY_SDIV_K = 8, TINY_SMOD_K = 9,
    TINY_CMP_S = 10, TINY_CMP_U = 11, TINY_CMP_F64 = 12,
    TINY_AND = 13, TINY_OR = 14, TINY_NOT = 15, TINY_NULL_TEST = 16,
    TINY_CASE = 17, TINY_COALESCE = 18,
    TINY_CAST_INT_DEC = 19, TINY_CAST_DEC_F64 = 20,
    TINY_CAST_TO_F64 = 21, TINY_CAST_INT_CHK = 22, TINY_UNARY_S = 23,
};

struct TinyMagicDiv64 { uint64_t d, magic; uint8_t shift, flags, _pad[6]; };
static_assert(sizeof(TinyMagicDiv64) == 24u, "TinyMagicDiv64 layout");
struct TinyAluInstr { uint8_t op, dst, s0, s1, s2, aux, use_mask, _pad; uint64_t imm; };
static_assert(sizeof(TinyAluInstr) == 16u, "TinyAluInstr layout");
struct TinyColPtr { const void *data; const void *valid; };

struct alignas(16) TinyAluProg {
    TinyAluInstr instrs[kTinyMaxInstrs]; // 640 B
    TinyColPtr cols[kTinyMaxInputs];     // 128 B
    TinyMagicDiv64 divs[kTinyMaxDivs];   // 96 B
    uint8_t col_tag[kTinyMaxInputs];     // 8 B: 0..10 no-null, 16..26 bitmask, 32..42 u8
    uint16_t num_instrs;
    uint8_t output_reg, output_dtype, active, _pad[11];
};
static_assert(sizeof(TinyAluProg) % 16u == 0u, "TinyAluProg 16B aligned");

struct TinyEmptyProg { uint32_t unused; };
struct TinyAggColMeta {
    const void *data; const void *valid; const uint64_t *filter_bits;
    uint8_t agg_op, dtype, col_tag, is_int_avg, is_inline_expr, has_filter, _pad[2];
};
struct TinyAluA0Plan {
    TinyAggColMeta aggs[kTinyMaxAggs];
    TinyAluProg filter_prog, agg_progs[kTinyMaxAggs];
    uint32_t num_aggs, inline_agg_mask; uint8_t has_filter, _pad[7];
};
struct TinyAluA4Plan {
    TinyColPtr key0_ptr, key1_ptr;
    uint8_t key0_tag, key0_dtype, key1_tag, key1_dtype;
    uint8_t is_pair32, allow_null_key, has_filter, has_key_expr;
    uint32_t num_aggs, inline_agg_mask; int8_t coal_agg_idx; uint8_t cstar_mask, _pad[6];
    TinyAggColMeta aggs[kTinyMaxAggs];
    TinyAluProg filter_prog, key_prog, agg_progs[kTinyMaxAggs];
};
struct TinyAluSourceProg {
    const TqexExprProgramDesc *prog = nullptr; const tqex_expr::ExprProgramMeta *meta = nullptr;
    const tqex_expr::ExprDeviceCol *inputs = nullptr; uint32_t num_inputs = 0u;
};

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
    case TQEX_TCR_I8:  val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(data)[row])); return true;
    case TQEX_TCR_I16: val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(data)[row])); return true;
    case TQEX_TCR_I32: val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[row])); return true;
    case TQEX_TCR_I64: val_out = static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]); return true;
    case TQEX_TCR_U8:  val_out = static_cast<const uint8_t *>(data)[row]; return true;
    case TQEX_TCR_U16: val_out = static_cast<const uint16_t *>(data)[row]; return true;
    case TQEX_TCR_U32: val_out = static_cast<const uint32_t *>(data)[row]; return true;
    case TQEX_TCR_U64: val_out = static_cast<const uint64_t *>(data)[row]; return true;
    case TQEX_TCR_F32: val_out = tqex_semantics::FloatToBits(static_cast<const float *>(data)[row]); return true;
    case TQEX_TCR_F64: val_out = tqex_semantics::DoubleToBits(static_cast<const double *>(data)[row]); return true;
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
__device__ __forceinline__ tqex_expr_inline::InlineEvalResult64 EvalTinyAluProg(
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
                    ok = (ins.op == TINY_ADD_S) ? tqex_semantics::CheckedAddI64(sa, sb, sr)
                         : ((ins.op == TINY_SUB_S) ? tqex_semantics::CheckedSubI64(sa, sb, sr) : TinyCheckedMulI64(sa, sb, sr));
                    if (ok && ins.aux == 4u) { const int64_t ma = static_cast<int64_t>(ins.imm); ok = (sr >= -ma && sr <= ma); }
                }
                if (ok) { res = static_cast<uint64_t>(sr); rv = true; } else ovf = true;
            } break;
        case TINY_F64_ARITH:
            if (va && vb) {
                const double da = tqex_semantics::BitsToDouble(a), db = tqex_semantics::BitsToDouble(b);
                res = tqex_semantics::DoubleToBits((ins.aux == 0u) ? (da + db) : ((ins.aux == 1u) ? (da - db) : (da * db))); rv = true;
            } break;
        case TINY_F64_DIV_K:
            if (va && vb) {
                const double q = TinyFastF64DivK(tqex_semantics::BitsToDouble(a), tqex_semantics::BitsToDouble(sp.divs[ins.aux].d), tqex_semantics::BitsToDouble(ins.imm));
                res = tqex_semantics::DoubleToBits(tqex_semantics::CanonicalizeF64(q)); rv = true;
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
                    ua = tqex_semantics::DoubleTotalOrderKey(tqex_semantics::BitsToDouble(ua));
                    ub = tqex_semantics::DoubleTotalOrderKey(tqex_semantics::BitsToDouble(ub));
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
                    const double frac = TinyFastF64DivK(static_cast<double>(rem_i), static_cast<double>(md.d), tqex_semantics::BitsToDouble(ins.imm));
                    dr = (q_i != 0LL) ? (static_cast<double>(q_i) + frac) : frac;
                }
                res = tqex_semantics::DoubleToBits(dr); rv = true;
            } break;
        case TINY_CAST_TO_F64:
            if (va) {
                const double d = (ins.aux == 0u) ? static_cast<double>(static_cast<int64_t>(a))
                                 : ((ins.aux == 2u) ? static_cast<double>(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a)))
                                    : ((ins.aux == 3u) ? tqex_semantics::BitsToDouble(a) : static_cast<double>(a)));
                res = tqex_semantics::DoubleToBits(d); rv = true;
            } break;
        case TINY_CAST_INT_CHK:
            if (va) {
                bool ok = true;
                if (ins.aux <= TQEX_TCR_I64) {
                    const int64_t lo = tqex_expr::SignedMinFor(ins.aux), hi = tqex_expr::SignedMaxFor(ins.aux);
                    ok = (s1 != 0u) ? (static_cast<int64_t>(a) >= lo && static_cast<int64_t>(a) <= hi) : (a <= static_cast<uint64_t>(hi));
                } else ok = !(s1 != 0u && static_cast<int64_t>(a) < 0LL) && a <= tqex_expr::UnsignedMaxFor(ins.aux);
                if (ok) { res = a; rv = true; } else ovf = true;
            } break;
        case TINY_UNARY_S:
            if (va) {
                if (ins.aux == 2u) { res = tqex_semantics::DoubleToBits(-tqex_semantics::BitsToDouble(a)); rv = true; }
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
    return tqex_expr_inline::InlineEvalResult64{ok ? TinySelReg(out_r, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL,
                                                ok ? uint8_t{1u} : uint8_t{0u},
                                                ovf ? uint8_t{1u} : uint8_t{0u}, {0u, 0u}};
}

// ---------------------------------------------------------------------------
// A0 Ungrouped & A4 Inline64 Grouped Tiny ALU Multi-Agg Kernels (0 CALL, 0 STL)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void TinyAccumCompact(uint8_t op, uint8_t is_iavg, uint8_t dt,
                                                 uint64_t raw, uint64_t &u0, uint64_t &u1,
                                                 uint64_t &cnt, uint32_t &ovf_bit, uint32_t *d_ovf) {
    if (op == TQEX_GAGG_OP_COUNT) { u0 += 1ULL; return; }
    if (op == TQEX_GAGG_OP_SUM_I128 || (op == TQEX_GAGG_OP_AVG && is_iavg != 0u)) {
        const auto v = tqex_expr_inline::InlineScalarToI128(dt, raw);
        tqex_semantics::SignedI128 next{};
        if (!tqex_semantics::CheckedAddI128({u0, static_cast<int64_t>(u1)}, v, next) &&
            op == TQEX_GAGG_OP_SUM_I128) { ovf_bit = 1u; atomicOr(d_ovf, 1u); }
        u0 = next.lo; u1 = static_cast<uint64_t>(next.hi); cnt += 1ULL;
    } else if (op == TQEX_GAGG_OP_SUM_F64 || op == TQEX_GAGG_OP_AVG) {
        const double x = tqex_expr_inline::InlineScalarToDouble(dt, raw);
        u0 = tqex_semantics::DoubleToBits((cnt == 0ULL) ? x : (tqex_semantics::BitsToDouble(u0) + x)); cnt += 1ULL;
    } else if (op == TQEX_GAGG_OP_MIN || op == TQEX_GAGG_OP_MAX) {
        const uint64_t ok = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(dt, raw);
        if (cnt == 0ULL || ((op == TQEX_GAGG_OP_MIN) ? (ok < u0) : (ok > u0))) u0 = ok;
        cnt += 1ULL;
    }
}

__device__ __forceinline__ void TinyCombinePartial(uint8_t op, uint8_t is_iavg, GaggPartialAggState &dst,
                                                   const GaggPartialAggState &src, uint32_t *d_ovf) {
    if (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT) { dst.u0 += src.u0; return; }
    if (src.u3 == 0ULL) return;
    if (dst.u3 == 0ULL) { dst = src; return; }
    if (op == TQEX_GAGG_OP_SUM_I128 || (op == TQEX_GAGG_OP_AVG && is_iavg != 0u)) {
        const int64_t ahi = static_cast<int64_t>(dst.u1), bhi = static_cast<int64_t>(src.u1);
        const bool ovf_in = (dst.u2 != ((ahi < 0) ? ~0ULL : 0ULL)) || (src.u2 != ((bhi < 0) ? ~0ULL : 0ULL));
        tqex_semantics::SignedI128 next{};
        const bool ok = tqex_semantics::CheckedAddI128({dst.u0, ahi}, {src.u0, bhi}, next);
        if (!ok && op == TQEX_GAGG_OP_SUM_I128) atomicOr(d_ovf, 1u);
        const uint64_t ext = (next.hi < 0) ? ~0ULL : 0ULL;
        dst.u0 = next.lo; dst.u1 = static_cast<uint64_t>(next.hi);
        dst.u2 = ((ovf_in || !ok) && op == TQEX_GAGG_OP_SUM_I128) ? (ext ^ 1ULL) : ext;
        dst.u3 += src.u3;
    } else if (op == TQEX_GAGG_OP_SUM_F64 || op == TQEX_GAGG_OP_AVG) { dst.d0 += src.d0; dst.u3 += src.u3; }
    else if (op == TQEX_GAGG_OP_MIN) { if (src.u0 < dst.u0) dst.u0 = src.u0; dst.u3 += src.u3; }
    else if (op == TQEX_GAGG_OP_MAX) { if (src.u0 > dst.u0) dst.u0 = src.u0; dst.u3 += src.u3; }
}

template <bool kInlineFilter, bool kInlineAgg>
__launch_bounds__(256, 3)
__global__ void A0TinyAluMultiAggKernel(
    const TinyAluA0Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_active_rows_or_null, uint64_t num_rows,
    GaggPartialAggState *__restrict__ block_out, uint32_t *__restrict__ d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    __shared__ TinyAggColMeta s_agg_m[kTinyMaxAggs];
    __shared__ std::conditional_t<kInlineFilter, TinyAluProg, TinyEmptyProg> s_filt;
    __shared__ std::conditional_t<kInlineAgg, TinyAluProg, TinyEmptyProg> s_agg[kInlineAgg ? kTinyMaxAggs : 1u];

    const uint32_t tid = threadIdx.x, num_aggs = d_plan->num_aggs;
    if (tid < num_aggs && tid < kTinyMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kInlineFilter) CopyTinyProgToShared(&d_plan->filter_prog, s_filt);
    if constexpr (kInlineAgg) {
        for (uint32_t a = 0u; a < num_aggs && a < kTinyMaxAggs; ++a)
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) CopyTinyProgToShared(&d_plan->agg_progs[a], s_agg[a]);
    }
    __syncthreads();

    uint64_t au0_0 = 0ULL, au0_1 = 0ULL, au0_2 = 0ULL, au0_3 = 0ULL;
    uint64_t au1_0 = 0ULL, au1_1 = 0ULL, au1_2 = 0ULL, au1_3 = 0ULL;
    uint64_t ac_0 = 0ULL, ac_1 = 0ULL, ac_2 = 0ULL, ac_3 = 0ULL;
    uint32_t ovf_mask = 0u;
    auto sel4 = [](uint32_t a, uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3) -> uint64_t {
        return ((a & 2u) != 0u) ? (((a & 1u) != 0u) ? v3 : v2) : (((a & 1u) != 0u) ? v1 : v0);
    };
    auto wr4 = [](uint32_t a, uint64_t v, uint64_t &v0, uint64_t &v1, uint64_t &v2, uint64_t &v3) {
        if (a == 0u) v0 = v; if (a == 1u) v1 = v; if (a == 2u) v2 = v; if (a == 3u) v3 = v;
    };

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    bool aborted = false;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows && !aborted; i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg(s_filt, r);
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; continue; }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        #pragma unroll 1
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const TinyAggColMeta &am = s_agg_m[a];
            if (am.has_filter != 0u && !RowIsValid(am.filter_bits, r)) continue;
            if (am.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                wr4(a, sel4(a, au0_0, au0_1, au0_2, au0_3) + 1ULL, au0_0, au0_1, au0_2, au0_3);
                continue;
            }
            uint64_t raw = 0ULL; uint8_t vdt = am.dtype; bool valid = false;
            if constexpr (kInlineAgg) {
                if (am.is_inline_expr != 0u) {
                    const auto ares = EvalTinyAluProg(s_agg[a], r);
                    if (ares.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
                    valid = (ares.valid != 0u); raw = ares.val; vdt = s_agg[a].output_dtype;
                } else valid = TinyLoadCol(am.data, am.valid, am.col_tag, r, raw);
            } else valid = TinyLoadCol(am.data, am.valid, am.col_tag, r, raw);
            if (!valid) continue;
            uint64_t u0 = sel4(a, au0_0, au0_1, au0_2, au0_3), u1 = sel4(a, au1_0, au1_1, au1_2, au1_3);
            uint64_t cc = sel4(a, ac_0, ac_1, ac_2, ac_3); uint32_t ob = (ovf_mask >> a) & 1u;
            TinyAccumCompact(am.agg_op, am.is_int_avg, vdt, raw, u0, u1, cc, ob, d_overflow);
            wr4(a, u0, au0_0, au0_1, au0_2, au0_3); wr4(a, u1, au1_0, au1_1, au1_2, au1_3);
            wr4(a, cc, ac_0, ac_1, ac_2, ac_3); if (ob != 0u) ovf_mask |= (1u << a);
        }
    }

    #pragma unroll 1
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const TinyAggColMeta &am = s_agg_m[a];
        GaggPartialAggState st{};
        const uint64_t u0 = sel4(a, au0_0, au0_1, au0_2, au0_3), u1 = sel4(a, au1_0, au1_1, au1_2, au1_3);
        const uint64_t cc = sel4(a, ac_0, ac_1, ac_2, ac_3);
        if (am.agg_op == TQEX_GAGG_OP_COUNT_STAR || am.agg_op == TQEX_GAGG_OP_COUNT) st.u0 = u0;
        else if (am.agg_op == TQEX_GAGG_OP_SUM_I128 || (am.agg_op == TQEX_GAGG_OP_AVG && am.is_int_avg != 0u)) {
            st.u0 = u0; st.u1 = u1; st.u3 = cc;
            const uint64_t ext = (static_cast<int64_t>(u1) < 0) ? ~0ULL : 0ULL;
            st.u2 = (((ovf_mask >> a) & 1u) != 0u && am.agg_op == TQEX_GAGG_OP_SUM_I128) ? (ext ^ 1ULL) : ext;
        } else if (am.agg_op == TQEX_GAGG_OP_SUM_F64 || am.agg_op == TQEX_GAGG_OP_AVG) {
            st.d0 = tqex_semantics::BitsToDouble(u0); st.u3 = cc;
        } else { st.u0 = u0; st.u3 = cc; }
        s_part[tid] = st; __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) TinyCombinePartial(am.agg_op, am.is_int_avg, s_part[tid], s_part[tid + s], d_overflow);
            __syncthreads();
        }
        if (tid == 0u) block_out[static_cast<size_t>(a) * gridDim.x + blockIdx.x] = s_part[0];
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t TinyCombLookup(uint32_t *s_slot, uint32_t comb_slots, uint32_t slot) {
    const uint32_t sh = (comb_slots >= 256u) ? 8u : ((comb_slots >= 128u) ? 7u : 6u);
    const uint32_t cs = (slot ^ (slot >> sh)) & (comb_slots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    return (cur == slot) ? cs : comb_slots;
}

// Separate pure-SMEM and pure-GMEM atomic helpers (zero generic-pointer QSPC overhead).
template <bool kWithMinMax>
__device__ __forceinline__ void TinyAccumSmem(
    uint8_t op, uint8_t is_iavg, SmemWord64 *s_pool, uint32_t base, uint32_t cs, uint32_t comb_slots,
    uint64_t lo_ok, int64_t hi, double d_val, uint64_t cnt) {
    if (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT) AtomicAddU64(&s_pool[base + cs].u, cnt);
    else if (op == TQEX_GAGG_OP_SUM_I128 || (op == TQEX_GAGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + comb_slots + cs].u, &s_pool[base + 2u * comb_slots + cs].u, {lo_ok, hi});
        uint64_t *pd = &s_pool[base + 3u * comb_slots + cs].u;
        if (op == TQEX_GAGG_OP_AVG) AtomicAddU64(pd, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(pd) == 0ULL) AtomicAddU64(pd, 1ULL);
    } else if (op == TQEX_GAGG_OP_SUM_F64 || op == TQEX_GAGG_OP_AVG) {
        AtomicAddF64(&s_pool[base + cs].d, d_val);
        uint64_t *pb = &s_pool[base + comb_slots + cs].u;
        if (op == TQEX_GAGG_OP_AVG) AtomicAddU64(pb, cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(pb) == 0ULL) AtomicAddU64(pb, 1ULL);
    } else if constexpr (kWithMinMax) {
        if (op == TQEX_GAGG_OP_MIN) AtomicMinU64(&s_pool[base + cs].u, lo_ok); else if (op == TQEX_GAGG_OP_MAX) AtomicMaxU64(&s_pool[base + cs].u, lo_ok);
        uint64_t *pb = &s_pool[base + comb_slots + cs].u;
        if (*reinterpret_cast<const volatile uint64_t *>(pb) == 0ULL) AtomicAddU64(pb, 1ULL);
    }
}

template <bool kWithMinMax, bool kWithExt>
__device__ __forceinline__ void TinyAccumGlobal(
    uint8_t op, uint8_t is_iavg, const AggSoaPtrs &p, uint32_t slot,
    uint64_t lo_ok, int64_t hi, uint64_t ext, double d_val, uint64_t cnt) {
    if (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT) AtomicAddU64(&p.u64_a[slot], cnt);
    else if (op == TQEX_GAGG_OP_SUM_I128 || (op == TQEX_GAGG_OP_AVG && is_iavg != 0u)) {
        AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], {lo_ok, hi});
        if constexpr (kWithExt) { const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL; if (ext != sgn) AtomicAddU64(&p.u64_c[slot], ext - sgn); }
        if (op == TQEX_GAGG_OP_AVG) AtomicAddU64(&p.u64_d[slot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) AtomicAddU64(&p.u64_d[slot], 1ULL);
    } else if (op == TQEX_GAGG_OP_SUM_F64 || op == TQEX_GAGG_OP_AVG) {
        AtomicAddF64(&p.f64_a[slot], d_val);
        if (op == TQEX_GAGG_OP_AVG) AtomicAddU64(&p.u64_b[slot], cnt);
        else if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) AtomicAddU64(&p.u64_b[slot], 1ULL);
    } else if constexpr (kWithMinMax) {
        if (op == TQEX_GAGG_OP_MIN) AtomicMinU64(&p.u64_a[slot], lo_ok); else if (op == TQEX_GAGG_OP_MAX) AtomicMaxU64(&p.u64_a[slot], lo_ok);
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) AtomicAddU64(&p.u64_b[slot], 1ULL);
    }
}

template <bool kInlineFilter, bool kInlineKey, bool kInlineAgg>
__launch_bounds__(256, 3)
__global__ void A4TinyAluInline64MultiAggKernel(
    const TinyAluA4Plan *__restrict__ d_plan, const uint64_t *__restrict__ global_filter,
    const uint32_t *__restrict__ d_row_ids_or_null, uint64_t num_rows,
    uint64_t *__restrict__ d_inline_keys, uint32_t *__restrict__ d_inline_rep,
    const AggSoaSet *__restrict__ d_slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *__restrict__ d_need_grow, uint32_t *__restrict__ d_overflow) {
    __shared__ uint32_t s_comb_slot[kTinyCombMaxSlots];
    __shared__ SmemWord64 s_comb_pool[kTinyCombPoolWords];
    __shared__ uint16_t s_agg_off[kTinyMaxAggs];
    __shared__ TinyAggColMeta s_agg_m[kTinyMaxAggs];
    __shared__ std::conditional_t<kInlineFilter, TinyAluProg, TinyEmptyProg> s_filt;
    __shared__ std::conditional_t<kInlineKey, TinyAluProg, TinyEmptyProg> s_key;
    __shared__ std::conditional_t<kInlineAgg, TinyAluProg, TinyEmptyProg> s_agg[kInlineAgg ? kTinyMaxAggs : 1u];

    const uint32_t tid = threadIdx.x, num_aggs = d_plan->num_aggs;
    const AggSoaSet &slot_soa = *d_slot_soa;
    if (tid < num_aggs && tid < kTinyMaxAggs) s_agg_m[tid] = d_plan->aggs[tid];
    if constexpr (kInlineFilter) CopyTinyProgToShared(&d_plan->filter_prog, s_filt);
    if constexpr (kInlineKey) CopyTinyProgToShared(&d_plan->key_prog, s_key);
    if constexpr (kInlineAgg) {
        for (uint32_t a = 0u; a < num_aggs && a < kTinyMaxAggs; ++a)
            if ((d_plan->inline_agg_mask & (1u << a)) != 0u) CopyTinyProgToShared(&d_plan->agg_progs[a], s_agg[a]);
    }
    __syncthreads();

    uint32_t wps = 0u; bool has_min = false;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(wps);
        const uint8_t op = s_agg_m[a].agg_op;
        wps += (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT) ? 1u
               : ((op == TQEX_GAGG_OP_SUM_I128 || (op == TQEX_GAGG_OP_AVG && s_agg_m[a].is_int_avg != 0u)) ? 4u : 2u);
        if (op == TQEX_GAGG_OP_MIN) has_min = true;
    }
    const uint32_t comb_slots = (wps == 0u) ? 0u : ((wps * 256u <= kTinyCombPoolWords) ? 256u
                                : ((wps * 128u <= kTinyCombPoolWords) ? 128u : ((wps * 64u <= kTinyCombPoolWords) ? 64u : 0u)));
    if (comb_slots != 0u) {
        for (uint32_t i = tid; i < comb_slots * wps; i += kBlockThreads) s_comb_pool[i].u = 0ULL;
        if (tid < comb_slots) s_comb_slot[tid] = kEmptyRowId;
    }
    __syncthreads();
    if (comb_slots != 0u && has_min) {
        for (uint32_t a = 0u; a < num_aggs; ++a)
            if (s_agg_m[a].agg_op == TQEX_GAGG_OP_MIN && tid < comb_slots)
                s_comb_pool[static_cast<uint32_t>(s_agg_off[a]) * comb_slots + tid].u = ~0ULL;
        __syncthreads();
    }

    const TinyColPtr k0_ptr = d_plan->key0_ptr, k1_ptr = d_plan->key1_ptr;
    const uint8_t k0_tag = d_plan->key0_tag, k0_dt = d_plan->key0_dtype, k1_tag = d_plan->key1_tag, k1_dt = d_plan->key1_dtype;
    const bool is_pair32 = d_plan->is_pair32 != 0u, allow_null_key = d_plan->allow_null_key != 0u;
    const int8_t coal_idx = d_plan->coal_agg_idx; const uint32_t cstar_mask = d_plan->cstar_mask;
    uint64_t row_begin = 0ULL, row_end = 0ULL; ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap), null_slot = static_cast<uint32_t>(cap + 1ULL);

    bool has_prev = false, prev_is_null = false, aborted = false;
    uint64_t prev_key = 0ULL, r_cstar = 0ULL, r_lo = 0ULL, r_cnt = 0ULL;
    int64_t r_hi = 0LL; double r_d = 0.0; uint32_t prev_slot = kEmptyRowId, iter = 0u;

    auto flush_run = [&]() {
        if (r_cstar == 0ULL && r_cnt == 0ULL) return;
        const uint32_t cs = (comb_slots != 0u) ? TinyCombLookup(s_comb_slot, comb_slots, prev_slot) : 0u;
        const bool hit = (comb_slots != 0u && cs < comb_slots);
        for (uint32_t m = cstar_mask; r_cstar != 0ULL && m != 0u; m &= (m - 1u)) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            if (hit) AtomicAddU64(&s_comb_pool[static_cast<uint32_t>(s_agg_off[a]) * comb_slots + cs].u, r_cstar);
            else AtomicAddU64(&slot_soa.ptrs[a].u64_a[prev_slot], r_cstar);
        }
        r_cstar = 0ULL;
        if (coal_idx >= 0 && r_cnt != 0ULL) {
            const uint32_t a = static_cast<uint32_t>(coal_idx);
            if (hit) TinyAccumSmem<false>(s_agg_m[a].agg_op, s_agg_m[a].is_int_avg, s_comb_pool, static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs, comb_slots, r_lo, r_hi, r_d, r_cnt);
            else TinyAccumGlobal<false, false>(s_agg_m[a].agg_op, s_agg_m[a].is_int_avg, slot_soa.ptrs[a], prev_slot, r_lo, r_hi, 0ULL, r_d, r_cnt);
            r_lo = 0ULL; r_hi = 0LL; r_d = 0.0; r_cnt = 0ULL;
        }
    };

    for (uint64_t i = row_begin + tid; i < row_end && !aborted; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u && ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
            *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) { aborted = true; break; }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if constexpr (kInlineFilter) {
            const auto fres = EvalTinyAluProg(s_filt, r);
            if (fres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
            if (fres.valid == 0u || fres.val == 0ULL) continue;
        }
        uint64_t key = 0ULL; bool key_is_null = false;
        if constexpr (kInlineKey) {
            const auto kres = EvalTinyAluProg(s_key, r);
            if (kres.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
            if (kres.valid == 0u) key_is_null = true;
            else key = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(s_key.output_dtype, kres.val);
        } else {
            uint64_t kv0 = 0ULL;
            if (!TinyLoadCol(k0_ptr.data, k0_ptr.valid, k0_tag, r, kv0)) key_is_null = allow_null_key;
            else {
                const uint64_t ek0 = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(k0_dt, kv0);
                if (is_pair32) {
                    uint64_t kv1 = 0ULL; (void)TinyLoadCol(k1_ptr.data, k1_ptr.valid, k1_tag, r, kv1);
                    key = ((ek0 & 0xFFFFFFFFULL) << 32u) | (tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(k1_dt, kv1) & 0xFFFFFFFFULL);
                } else key = ek0;
            }
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) matched = prev_slot;
        else {
            if (has_prev) flush_run();
            if (key_is_null || key == kEmptyInlineKey) {
                const uint32_t xsl = key_is_null ? null_slot : sentinel_slot;
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[xsl]) == kEmptyRowId)
                    (void)atomicCAS(&d_inline_rep[xsl], kEmptyRowId, r);
                matched = xsl;
            } else {
                uint64_t sl = SplitMix64(key) & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) { matched = static_cast<uint32_t>(sl); break; }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev = AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) { d_inline_rep[sl] = r; matched = static_cast<uint32_t>(sl); break; }
                        if (prev == key) { matched = static_cast<uint32_t>(sl); break; }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) { atomicOr(d_need_grow, 1u); aborted = true; break; }
            }
            has_prev = true; prev_is_null = key_is_null; prev_key = key; prev_slot = matched;
        }
        if (cstar_mask != 0u) ++r_cstar;
        uint32_t cs = comb_slots; bool cs_done = false;
        #pragma unroll 1
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const TinyAggColMeta &am = s_agg_m[a];
            if (am.agg_op == TQEX_GAGG_OP_COUNT_STAR) continue;
            uint64_t raw = 0ULL; uint8_t vdt = am.dtype; bool valid = false;
            if constexpr (kInlineAgg) {
                if (am.is_inline_expr != 0u) {
                    const auto ares = EvalTinyAluProg(s_agg[a], r);
                    if (ares.overflow != 0u) { atomicOr(d_overflow, 1u); aborted = true; break; }
                    valid = (ares.valid != 0u); raw = ares.val; vdt = s_agg[a].output_dtype;
                } else valid = TinyLoadCol(am.data, am.valid, am.col_tag, r, raw);
            } else valid = TinyLoadCol(am.data, am.valid, am.col_tag, r, raw);
            if (!valid) continue;
            if (static_cast<int8_t>(a) == coal_idx) {
                if (am.agg_op == TQEX_GAGG_OP_COUNT) ++r_cnt;
                else if (am.agg_op == TQEX_GAGG_OP_SUM_I128 || (am.agg_op == TQEX_GAGG_OP_AVG && am.is_int_avg != 0u)) {
                    const auto v = tqex_expr_inline::InlineScalarToI128(vdt, raw);
                    tqex_semantics::SignedI128 nxt{};
                    if (tqex_semantics::CheckedAddI128({r_lo, r_hi}, v, nxt)) { r_lo = nxt.lo; r_hi = nxt.hi; ++r_cnt; }
                    else { TinyAccumGlobal<false, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], matched, v.lo, v.hi, 0ULL, 0.0, 1ULL); }
                } else { const double x = tqex_expr_inline::InlineScalarToDouble(vdt, raw); r_d = (r_cnt == 0ULL) ? x : (r_d + x); ++r_cnt; }
            } else {
                if (!cs_done && comb_slots != 0u) { cs = TinyCombLookup(s_comb_slot, comb_slots, matched); cs_done = true; }
                uint64_t lo_ok = 0ULL; int64_t hi_v = 0LL; double dv = 0.0;
                if (am.agg_op == TQEX_GAGG_OP_SUM_I128 || (am.agg_op == TQEX_GAGG_OP_AVG && am.is_int_avg != 0u)) {
                    const auto v = tqex_expr_inline::InlineScalarToI128(vdt, raw); lo_ok = v.lo; hi_v = v.hi;
                } else if (am.agg_op == TQEX_GAGG_OP_SUM_F64 || am.agg_op == TQEX_GAGG_OP_AVG) {
                    dv = tqex_expr_inline::InlineScalarToDouble(vdt, raw);
                } else if (am.agg_op == TQEX_GAGG_OP_MIN || am.agg_op == TQEX_GAGG_OP_MAX) {
                    lo_ok = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(vdt, raw);
                }
        if (comb_slots != 0u && cs < comb_slots) TinyAccumSmem<true>(am.agg_op, am.is_int_avg, s_comb_pool, static_cast<uint32_t>(s_agg_off[a]) * comb_slots, cs, comb_slots, lo_ok, hi_v, dv, 1ULL);
                else TinyAccumGlobal<true, false>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], matched, lo_ok, hi_v, 0ULL, dv, 1ULL);
            }
        }
    }

    if (!aborted && has_prev) flush_run();
    if (comb_slots == 0u) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u || tid >= comb_slots) return;
    const uint32_t sl = s_comb_slot[tid];
    if (sl == kEmptyRowId) return;
    #pragma unroll 1
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const TinyAggColMeta &am = s_agg_m[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
        const bool is_i128 = (am.agg_op == TQEX_GAGG_OP_SUM_I128 || (am.agg_op == TQEX_GAGG_OP_AVG && am.is_int_avg != 0u));
        const uint64_t cnt = (am.agg_op == TQEX_GAGG_OP_COUNT_STAR || am.agg_op == TQEX_GAGG_OP_COUNT)
                             ? s_comb_pool[base + tid].u : s_comb_pool[base + (is_i128 ? 3u : 1u) * comb_slots + tid].u;
        if (cnt == 0ULL) continue;
        const uint64_t lo_ok = s_comb_pool[base + tid].u, ext = is_i128 ? s_comb_pool[base + 2u * comb_slots + tid].u : 0ULL;
        const int64_t hi_v = is_i128 ? static_cast<int64_t>(s_comb_pool[base + comb_slots + tid].u) : 0LL;
        TinyAccumGlobal<true, true>(am.agg_op, am.is_int_avg, slot_soa.ptrs[a], sl, lo_ok, hi_v, ext, s_comb_pool[base + tid].d, cnt);
    }
}

inline bool TryLaunchA0TinyAluMultiAgg(hipStream_t stream, const GaggResolvedContext &ctx,
                                       const TinyAluA0Plan *h_plan, uint32_t nblocks,
                                       GaggPartialAggState *d_part, uint32_t *d_overflow,
                                       void *d_stage_buf, size_t stage_cap) {
    if (!h_plan || stage_cap < sizeof(TinyAluA0Plan)) return false;
    auto *d_plan = static_cast<TinyAluA0Plan *>(d_stage_buf);
    if (!StageH2DAsync(d_plan, h_plan, sizeof(TinyAluA0Plan), stream)) return false;
    const bool hf = h_plan->has_filter != 0u, ha = h_plan->inline_agg_mask != 0u;
    if (hf && ha) A0TinyAluMultiAggKernel<true, true><<<nblocks, kBlockThreads, 0, stream>>>(d_plan, ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count, d_part, d_overflow);
    else if (hf) A0TinyAluMultiAggKernel<true, false><<<nblocks, kBlockThreads, 0, stream>>>(d_plan, ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count, d_part, d_overflow);
    else A0TinyAluMultiAggKernel<false, true><<<nblocks, kBlockThreads, 0, stream>>>(d_plan, ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count, d_part, d_overflow);
    return true;
}

inline void LaunchA4TinyAluInline64Kernel(
    hipStream_t stream, uint32_t igrid, const TinyAluA4Plan &h_plan, const TinyAluA4Plan *d_plan,
    const uint64_t *global_filter, const uint32_t *d_act_rows, uint64_t n, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, const AggSoaSet *d_slot_soa, uint64_t ht_cap, uint64_t max_probe,
    uint32_t *d_need_grow, uint32_t *d_overflow) {
    auto go = [&](auto f_t, auto k_t, auto a_t) {
        A4TinyAluInline64MultiAggKernel<decltype(f_t)::value, decltype(k_t)::value, decltype(a_t)::value><<<igrid, kBlockThreads, 0, stream>>>(
            d_plan, global_filter, d_act_rows, n, d_inline_keys, d_inline_rep, d_slot_soa, ht_cap, max_probe, d_need_grow, d_overflow);
    };
    const bool hf = h_plan.has_filter != 0u, hk = h_plan.has_key_expr != 0u, ha = h_plan.inline_agg_mask != 0u;
    if (hf) {
        if (hk && ha) go(std::true_type{}, std::true_type{}, std::true_type{});
        else if (hk) go(std::true_type{}, std::true_type{}, std::false_type{});
        else if (ha) go(std::true_type{}, std::false_type{}, std::true_type{});
        else go(std::true_type{}, std::false_type{}, std::false_type{});
    } else if (hk && ha) go(std::false_type{}, std::true_type{}, std::true_type{});
    else if (hk) go(std::false_type{}, std::true_type{}, std::false_type{});
    else go(std::false_type{}, std::false_type{}, std::true_type{});
}

} // namespace
} // namespace tqex_gagg
