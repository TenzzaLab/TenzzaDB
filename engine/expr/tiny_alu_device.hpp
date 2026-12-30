// SPDX-License-Identifier: Apache-2.0
// Shared Zero-CALL <=80-register Universal TinyAlu IR, Host Compiler & Device Evaluator.
// Reusable across Filter, Projection, JoinResidual, SortKey/TopN, ZeroMat, Extended Agg,
// A0/A1/A4, and L2-Radix sinks. Reads FLAT and TENZZA_COL_FIXED_COMP columns directly
// via BlockFixedSegCache without unpack materialization.
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe, zero <cub>/<rocprim>).
#pragma once

#include "expr/expr_compressed_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace tenzza::expr::tiny {

inline constexpr uint32_t kTinyV2MaxInstrs = 48u;
inline constexpr uint32_t kTinyV2MaxInputs = 8u;
inline constexpr uint32_t kTinyV2MaxDivs = 4u;

enum TinyAluOpV2 : uint8_t {
    TINY2_COL = 0,
    TINY2_CONST = 1,
    TINY2_MOV = 2,
    TINY2_ADD_S = 3,
    TINY2_SUB_S = 4,
    TINY2_MUL_S = 5,
    TINY2_ADD_U = 6,
    TINY2_SUB_U = 7,
    TINY2_MUL_U = 8,
    TINY2_F64_ARITH = 9,       // aux: 0=ADD, 1=SUB, 2=MUL, 3=DIV
    TINY2_F64_DIV_K = 10,      // Markstein exact RN-even constant division
    TINY2_SDIV_K = 11,         // Granlund-Montgomery 64-bit signed constant division
    TINY2_SMOD_K = 12,         // Granlund-Montgomery 64-bit signed constant modulo
    TINY2_CMP_S = 13,          // aux: 0=EQ,1=NE,2=LT,3=LE,4=GT,5=GE
    TINY2_CMP_U = 14,
    TINY2_CMP_F64 = 15,
    TINY2_AND = 16,
    TINY2_OR = 17,
    TINY2_NOT = 18,
    TINY2_NULL_TEST = 19,      // aux: 0=IS_NULL,1=IS_NOT_NULL,2=IS_TRUE,3=IS_FALSE,4=IS_NOT_TRUE,5=IS_NOT_FALSE
    TINY2_CASE = 20,
    TINY2_COALESCE = 21,
    TINY2_CAST_INT_DEC = 22,
    TINY2_CAST_DEC_F64 = 23,
    TINY2_CAST_TO_F64 = 24,
    TINY2_CAST_INT_CHK = 25,
    TINY2_UNARY_S = 26,        // aux: 0=NEG_S,1=ABS_S,2=NEG_F64,3=ABS_F64,4=SIGN_S,5=SIGN_F64
    TINY2_BITWISE = 27,        // aux: 0=AND,1=OR,2=XOR,3=NOT (s2 holds dtype width mask flag)
    TINY2_MINMAX = 28,         // aux: bit0=is_least, bits[2:1]=0:signed,1:unsigned,2:f64
    TINY2_IS_DISTINCT = 29,    // aux: bit0=negate (IS NOT DISTINCT), bits[2:1]=0:signed,1:unsigned,2:f64
    TINY2_TEMPORAL = 30,       // s1=src_dt, s2=dst_dt, aux=TENZZA_EOP_* temporal opcode
    TINY2_F64_ROUND_OP = 31,   // aux: 0=FLOOR,1=CEIL,2=TRUNC
    TINY2_DEC64_DIV_K = 32,    // s1=div_idx, s2=is_i32_dst, aux=scale (0..18), imm=max_abs
    TINY2_EPOCH_MS = 33,       // s1=src_dt
    TINY2_IN_BITSET64 = 34,    // s0=val, s1=div_idx(base) or 0xFF(base=0), aux bit0=is_not, imm=mask
};

struct TinyMagicDiv64V2 {
    uint64_t d;
    uint64_t magic;
    uint8_t shift;
    uint8_t flags;             // bit0: add_n, bit1: pow2, bit2: d==1, bit3: negative_d
    uint8_t _pad[6];
};
static_assert(sizeof(TinyMagicDiv64V2) == 24u, "TinyMagicDiv64V2 layout");

struct TinyAluInstrV2 {
    uint8_t op;
    uint8_t dst;
    uint8_t s0;
    uint8_t s1;
    uint8_t s2;
    uint8_t aux;
    uint8_t use_mask;          // bit0: requires s0 valid, bit1: requires s1 valid, 0x80: custom null
    uint8_t _pad;
    uint64_t imm;
};
static_assert(sizeof(TinyAluInstrV2) == 16u, "TinyAluInstrV2 layout");

struct alignas(16) TinyAluProgV2 {
    TinyAluInstrV2 instrs[kTinyV2MaxInstrs];      // 768 B
    CompressedFixedColDev cols[kTinyV2MaxInputs]; // 512 B
    TinyMagicDiv64V2 divs[kTinyV2MaxDivs];        // 96 B
    uint16_t num_instrs;
    uint8_t num_inputs;
    uint8_t output_reg;
    uint8_t output_dtype;
    uint8_t has_compressed;
    uint8_t active;
    uint8_t _pad[9];
};
static_assert(std::is_trivially_copyable_v<TinyAluProgV2>, "TinyAluProgV2 must be trivially copyable");
static_assert(sizeof(TinyAluProgV2) % 16u == 0u, "TinyAluProgV2 must be 16-byte aligned");

// ============================================================================
// Device Register & Arithmetic Helpers (Zero CALL, Wave32/Wave64 Safe)
// ============================================================================

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ bool TinyV2IsFiniteF64(double x) {
    const uint64_t bits = tenzza::runtime::semantics::DoubleToBits(x);
    return ((bits >> 52u) & 0x7FFULL) != 0x7FFULL;
}

__device__ __forceinline__ bool TinyV2CheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    const int64_t lo = static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
    out = lo;
    return __mul64hi(a, b) == (lo >> 63);
}

__device__ __forceinline__ bool TinyV2CheckedMulU64(uint64_t a, uint64_t b, uint64_t &out) {
    out = a * b;
    return __umul64hi(a, b) == 0ULL;
}

__device__ __forceinline__ int64_t TinyV2FastSignedDiv64(int64_t n, const TinyMagicDiv64V2 &m) {
    int64_t q = 0LL;
    if ((m.flags & 4u) != 0u) {
        q = n;
    } else if ((m.flags & 2u) != 0u) {
        const uint64_t bias = static_cast<uint64_t>(n >> 63) >> (64u - m.shift);
        q = static_cast<int64_t>(static_cast<uint64_t>(n) + bias) >> m.shift;
    } else {
        q = __mul64hi(n, static_cast<int64_t>(m.magic));
        if ((m.flags & 1u) != 0u) {
            q = static_cast<int64_t>(static_cast<uint64_t>(q) + static_cast<uint64_t>(n));
        }
        q >>= m.shift;
        q += static_cast<int64_t>(static_cast<uint64_t>(q) >> 63u);
    }
    return ((m.flags & 8u) != 0u) ? (-q) : q;
}

__device__ __forceinline__ double TinyV2FastF64DivK(double a, double b, double r_hi) {
    const double q0 = a * r_hi;
    if (a == 0.0 || !TinyV2IsFiniteF64(q0)) return q0;
    return fma(fma(-q0, b, a), r_hi, q0);
}

__device__ __forceinline__ uint64_t TinyV2SelReg(uint8_t i, uint64_t r0, uint64_t r1, uint64_t r2,
                                                 uint64_t r3, uint64_t r4, uint64_t r5,
                                                 uint64_t r6, uint64_t r7) {
    const uint64_t a01 = ((i & 1u) != 0u) ? r1 : r0;
    const uint64_t a23 = ((i & 1u) != 0u) ? r3 : r2;
    const uint64_t a45 = ((i & 1u) != 0u) ? r5 : r4;
    const uint64_t a67 = ((i & 1u) != 0u) ? r7 : r6;
    const uint64_t a03 = ((i & 2u) != 0u) ? a23 : a01;
    const uint64_t a47 = ((i & 2u) != 0u) ? a67 : a45;
    return ((i & 4u) != 0u) ? a47 : a03;
}

__device__ __forceinline__ void TinyV2WriteReg(uint8_t dst, uint64_t v, uint64_t &r0, uint64_t &r1,
                                               uint64_t &r2, uint64_t &r3, uint64_t &r4,
                                               uint64_t &r5, uint64_t &r6, uint64_t &r7) {
    if (dst == 0u) r0 = v;
    if (dst == 1u) r1 = v;
    if (dst == 2u) r2 = v;
    if (dst == 3u) r3 = v;
    if (dst == 4u) r4 = v;
    if (dst == 5u) r5 = v;
    if (dst == 6u) r6 = v;
    if (dst == 7u) r7 = v;
}

__device__ __forceinline__ bool TinyV2SignedFits(int64_t v, uint8_t aux, uint64_t ma) {
    if (aux == 0u) return true;
    if (aux == 1u) return v >= static_cast<int64_t>(INT32_MIN) && v <= static_cast<int64_t>(INT32_MAX);
    if (aux == 2u) return v >= static_cast<int64_t>(INT16_MIN) && v <= static_cast<int64_t>(INT16_MAX);
    if (aux == 3u) return v >= static_cast<int64_t>(INT8_MIN) && v <= static_cast<int64_t>(INT8_MAX);
    if (v == INT64_MIN) return false;
    const uint64_t av = (v < 0LL) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    return av <= ma;
}

__device__ __forceinline__ uint64_t TinyV2UnsignedMax(uint8_t aux) {
    if (aux == 1u) return 0xFFFFFFFFULL;
    if (aux == 2u) return 0xFFFFULL;
    if (aux == 3u) return 0xFFULL;
    return 0xFFFFFFFFFFFFFFFFULL;
}

__device__ __forceinline__ bool EvalTinyAluProgV2Dev(const TinyAluProgV2 &p, uint64_t row,
                                                     const BlockFixedSegCache *cache_opt,
                                                     uint64_t &val_out, bool &valid_out,
                                                     bool &overflow_out,
                                                     bool &need_fallback_out) {
    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL;
    uint64_t r4 = 0ULL, r5 = 0ULL, r6 = 0ULL, r7 = 0ULL;
    uint8_t vmask = 0u;
    uint8_t emask = 0u;
    overflow_out = false;
    need_fallback_out = false;

    const uint32_t n = p.num_instrs;
    for (uint32_t pc = 0u; pc < n; ++pc) {
        const TinyAluInstrV2 ins = p.instrs[pc];
        const uint8_t um = ins.use_mask;
        const bool v0 = (ins.s0 < 8u) && (((vmask >> (ins.s0 & 7u)) & 1u) != 0u);
        const bool v1 = (ins.s1 < 8u) && (((vmask >> (ins.s1 & 7u)) & 1u) != 0u);
        const bool e0 = (ins.s0 < 8u) && (((emask >> (ins.s0 & 7u)) & 1u) != 0u);
        const bool e1 = (ins.s1 < 8u) && (((emask >> (ins.s1 & 7u)) & 1u) != 0u);

        if ((um & 0x80u) == 0u) {
            if (((um & 1u) != 0u && e0) || ((um & 2u) != 0u && e1)) {
                emask |= static_cast<uint8_t>(1u << ins.dst);
                vmask &= static_cast<uint8_t>(~(1u << ins.dst));
                TinyV2WriteReg(ins.dst, 0ULL, r0, r1, r2, r3, r4, r5, r6, r7);
                continue;
            }
            if (((um & 1u) != 0u && !v0) || ((um & 2u) != 0u && !v1)) {
                emask &= static_cast<uint8_t>(~(1u << ins.dst));
                vmask &= static_cast<uint8_t>(~(1u << ins.dst));
                TinyV2WriteReg(ins.dst, 0ULL, r0, r1, r2, r3, r4, r5, r6, r7);
                continue;
            }
        }

        const uint64_t a =
            ((um & 1u) != 0u || um == 0x80u) ? TinyV2SelReg(ins.s0, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL;
        const uint64_t b =
            ((um & 2u) != 0u || um == 0x80u) ? TinyV2SelReg(ins.s1, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL;

        uint64_t out = 0ULL;
        bool ok = true;
        bool err = false;
        uint8_t chosen_err_reg = ins.s0;
        bool use_chosen_err = false;

        switch (ins.op) {
        case TINY2_COL: {
            bool fb = false;
            LoadCompressedFixedScalar64Dev(p.cols[ins.s0], ins.s0, row, cache_opt, out, ok, fb);
            if (fb) {
                need_fallback_out = true;
                valid_out = false;
                val_out = 0ULL;
                return false;
            }
            break;
        }
        case TINY2_CONST:
            out = ins.imm;
            ok = (ins.aux != 0u);
            break;
        case TINY2_MOV:
            out = a;
            break;
        case TINY2_ADD_S: {
            int64_t res = 0LL;
            if (!tenzza::runtime::semantics::CheckedAddI64(static_cast<int64_t>(a),
                                                           static_cast<int64_t>(b), res) ||
                !TinyV2SignedFits(res, ins.aux, ins.imm)) {
                err = true;
                ok = false;
                break;
            }
            out = static_cast<uint64_t>(res);
            break;
        }
        case TINY2_SUB_S: {
            int64_t res = 0LL;
            if (!tenzza::runtime::semantics::CheckedSubI64(static_cast<int64_t>(a),
                                                           static_cast<int64_t>(b), res) ||
                !TinyV2SignedFits(res, ins.aux, ins.imm)) {
                err = true;
                ok = false;
                break;
            }
            out = static_cast<uint64_t>(res);
            break;
        }
        case TINY2_MUL_S: {
            int64_t res = 0LL;
            if (!TinyV2CheckedMulI64(static_cast<int64_t>(a), static_cast<int64_t>(b), res) ||
                !TinyV2SignedFits(res, ins.aux, ins.imm)) {
                err = true;
                ok = false;
                break;
            }
            out = static_cast<uint64_t>(res);
            break;
        }
        case TINY2_ADD_U: {
            const uint64_t res = a + b;
            if (res < a || res > TinyV2UnsignedMax(ins.aux)) {
                err = true;
                ok = false;
                break;
            }
            out = res;
            break;
        }
        case TINY2_SUB_U: {
            if (a < b) {
                err = true;
                ok = false;
                break;
            }
            out = a - b;
            break;
        }
        case TINY2_MUL_U: {
            uint64_t res = 0ULL;
            if (!TinyV2CheckedMulU64(a, b, res) || res > TinyV2UnsignedMax(ins.aux)) {
                err = true;
                ok = false;
                break;
            }
            out = res;
            break;
        }
        case TINY2_F64_ARITH: {
            const double da = tenzza::runtime::semantics::BitsToDouble(a);
            const double db = tenzza::runtime::semantics::BitsToDouble(b);
            double dr = 0.0;
            if (ins.aux == 0u) dr = da + db;
            else if (ins.aux == 1u) dr = da - db;
            else if (ins.aux == 2u) dr = da * db;
            else dr = da / db;
            out = tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::CanonicalizeNaNF64(dr));
            break;
        }
        case TINY2_F64_DIV_K: {
            const double da = tenzza::runtime::semantics::BitsToDouble(a);
            const double db = tenzza::runtime::semantics::BitsToDouble(p.divs[ins.aux].d);
            const double r_hi = tenzza::runtime::semantics::BitsToDouble(ins.imm);
            out = tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::CanonicalizeNaNF64(TinyV2FastF64DivK(da, db, r_hi)));
            break;
        }
        case TINY2_SDIV_K: {
            const int64_t q = TinyV2FastSignedDiv64(static_cast<int64_t>(a), p.divs[ins.aux]);
            out = static_cast<uint64_t>(q);
            break;
        }
        case TINY2_SMOD_K: {
            const int64_t sa = static_cast<int64_t>(a);
            const TinyMagicDiv64V2 &m = p.divs[ins.aux];
            const int64_t q = TinyV2FastSignedDiv64(sa, m);
            const int64_t sd = ((m.flags & 8u) != 0u) ? (-static_cast<int64_t>(m.d))
                                                      : static_cast<int64_t>(m.d);
            out = static_cast<uint64_t>(sa - q * sd);
            break;
        }
        case TINY2_DEC64_DIV_K: {
            const int64_t sa = static_cast<int64_t>(a);
            const uint64_t mul10 = tenzza::runtime::semantics::Pow10U64(ins.aux);
            int64_t scaled = 0LL;
            if (!TinyV2CheckedMulI64(sa, static_cast<int64_t>(mul10), scaled)) {
                need_fallback_out = true;
                return false;
            }
            const int64_t q = TinyV2FastSignedDiv64(scaled, p.divs[ins.s1]);
            if (q == INT64_MIN) {
                err = true;
                ok = false;
                break;
            }
            const uint64_t aq = (q < 0LL) ? static_cast<uint64_t>(-q) : static_cast<uint64_t>(q);
            if (aq > ins.imm) {
                err = true;
                ok = false;
                break;
            }
            out = static_cast<uint64_t>(q);
            break;
        }
        case TINY2_CMP_S: {
            const int64_t sa = static_cast<int64_t>(a);
            const int64_t sb = static_cast<int64_t>(b);
            bool c = false;
            if (ins.aux == 0u) c = (sa == sb);
            else if (ins.aux == 1u) c = (sa != sb);
            else if (ins.aux == 2u) c = (sa < sb);
            else if (ins.aux == 3u) c = (sa <= sb);
            else if (ins.aux == 4u) c = (sa > sb);
            else c = (sa >= sb);
            out = c ? 1ULL : 0ULL;
            break;
        }
        case TINY2_CMP_U: {
            bool c = false;
            if (ins.aux == 0u) c = (a == b);
            else if (ins.aux == 1u) c = (a != b);
            else if (ins.aux == 2u) c = (a < b);
            else if (ins.aux == 3u) c = (a <= b);
            else if (ins.aux == 4u) c = (a > b);
            else c = (a >= b);
            out = c ? 1ULL : 0ULL;
            break;
        }
        case TINY2_CMP_F64: {
            const double da = tenzza::runtime::semantics::BitsToDouble(a);
            const double db = tenzza::runtime::semantics::BitsToDouble(b);
            bool c = false;
            if (ins.aux == 0u) c = tenzza::runtime::semantics::DoubleEqDuckDB(da, db);
            else if (ins.aux == 1u) c = !tenzza::runtime::semantics::DoubleEqDuckDB(da, db);
            else if (ins.aux == 2u) c = tenzza::runtime::semantics::DoubleLtDuckDB(da, db);
            else if (ins.aux == 3u) c = !tenzza::runtime::semantics::DoubleLtDuckDB(db, da);
            else if (ins.aux == 4u) c = tenzza::runtime::semantics::DoubleLtDuckDB(db, da);
            else c = !tenzza::runtime::semantics::DoubleLtDuckDB(da, db);
            out = c ? 1ULL : 0ULL;
            break;
        }
        case TINY2_AND: {
            bool ov = false;
            tenzza::runtime::semantics::SqlAnd(a != 0ULL, v0, b != 0ULL, v1, ov, ok);
            out = ov ? 1ULL : 0ULL;
            break;
        }
        case TINY2_OR: {
            bool ov = false;
            tenzza::runtime::semantics::SqlOr(a != 0ULL, v0, b != 0ULL, v1, ov, ok);
            out = ov ? 1ULL : 0ULL;
            break;
        }
        case TINY2_NOT:
            out = (a == 0ULL) ? 1ULL : 0ULL;
            break;
        case TINY2_NULL_TEST: {
            bool res = false;
            if (ins.aux == 0u) res = !v0;
            else if (ins.aux == 1u) res = v0;
            else if (ins.aux == 2u) res = (v0 && a != 0ULL);
            else if (ins.aux == 3u) res = (v0 && a == 0ULL);
            else if (ins.aux == 4u) res = (!v0 || a == 0ULL);
            else res = (!v0 || a != 0ULL);
            out = res ? 1ULL : 0ULL;
            ok = true;
            break;
        }
        case TINY2_CASE: {
            const bool take_then = (v0 && a != 0ULL);
            const uint8_t chosen = take_then ? ins.s1 : ins.s2;
            use_chosen_err = true;
            chosen_err_reg = chosen;
            ok = ((vmask >> chosen) & 1u) != 0u;
            out = ok ? TinyV2SelReg(chosen, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL;
            break;
        }
        case TINY2_COALESCE: {
            use_chosen_err = true;
            chosen_err_reg = v0 ? ins.s0 : ins.s1;
            if (v0) {
                out = a;
                ok = true;
            } else {
                out = b;
                ok = v1;
            }
            break;
        }
        case TINY2_CAST_INT_DEC: {
            const bool is_u = (ins.s1 != 0u);
            const bool is_try = (ins.s2 != 0u);
            const uint64_t scale_m = ins.imm;
            const int64_t lim = static_cast<int64_t>(p.divs[ins.aux].d);
            bool good = (!is_u || a <= static_cast<uint64_t>(INT64_MAX));
            int64_t sv = static_cast<int64_t>(a);
            if (good && scale_m != 1ULL) {
                if (scale_m == 0ULL) {
                    good = (sv == 0LL);
                    sv = 0LL;
                } else {
                    good = TinyV2CheckedMulI64(sv, static_cast<int64_t>(scale_m), sv);
                }
            }
            if (good) good = (sv > -lim && sv < lim);
            if (!good) {
                if (is_try) {
                    ok = false;
                    out = 0ULL;
                } else {
                    err = true;
                    ok = false;
                }
            } else {
                out = static_cast<uint64_t>(sv);
            }
            break;
        }
        case TINY2_CAST_DEC_F64: {
            const int64_t sv = static_cast<int64_t>(a);
            double dv = 0.0;
            if (ins.s1 == 0u) {
                dv = static_cast<double>(sv);
            } else {
                const TinyMagicDiv64V2 &m = p.divs[ins.aux];
                const int64_t q = TinyV2FastSignedDiv64(sv, m);
                const int64_t rem = sv - q * static_cast<int64_t>(m.d);
                const double inv = tenzza::runtime::semantics::BitsToDouble(ins.imm);
                dv = static_cast<double>(q) + static_cast<double>(rem) * inv;
            }
            out = tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::CanonicalizeNaNF64(dv));
            break;
        }
        case TINY2_CAST_TO_F64: {
            double dv = 0.0;
            if (ins.aux == 0u) dv = static_cast<double>(static_cast<int64_t>(a));
            else if (ins.aux == 1u) dv = static_cast<double>(a);
            else if (ins.aux == 2u) {
                dv = static_cast<double>(
                    tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)));
            } else {
                dv = (a != 0ULL) ? 1.0 : 0.0;
            }
            out = tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::CanonicalizeNaNF64(dv));
            break;
        }
        case TINY2_CAST_INT_CHK: {
            const uint8_t dst_dt = ins.s1;
            const bool is_try = (ins.s2 != 0u);
            bool good = true;
            if (ins.aux == 0u) {
                const int64_t sv = static_cast<int64_t>(a);
                const uint8_t sz = (dst_dt == TENZZA_DTYPE_I64) ? 0u
                                   : ((dst_dt == TENZZA_DTYPE_I32) ? 1u
                                      : ((dst_dt == TENZZA_DTYPE_I16) ? 2u : 3u));
                good = TinyV2SignedFits(sv, sz, 0ULL);
                out = static_cast<uint64_t>(sv);
            } else if (ins.aux == 1u) {
                const uint64_t smax = (dst_dt == TENZZA_DTYPE_I64) ? static_cast<uint64_t>(INT64_MAX)
                                      : ((dst_dt == TENZZA_DTYPE_I32) ? static_cast<uint64_t>(INT32_MAX)
                                         : ((dst_dt == TENZZA_DTYPE_I16) ? static_cast<uint64_t>(INT16_MAX)
                                                                         : static_cast<uint64_t>(INT8_MAX)));
                good = (a <= smax);
                out = a;
            } else if (ins.aux == 2u) {
                const int64_t sv = static_cast<int64_t>(a);
                const uint8_t sz = (dst_dt == TENZZA_DTYPE_U64) ? 0u
                                   : ((dst_dt == TENZZA_DTYPE_U32) ? 1u
                                      : ((dst_dt == TENZZA_DTYPE_U16) ? 2u : 3u));
                good = (sv >= 0LL && static_cast<uint64_t>(sv) <= TinyV2UnsignedMax(sz));
                out = static_cast<uint64_t>(sv);
            } else if (ins.aux == 3u) {
                const uint8_t sz = (dst_dt == TENZZA_DTYPE_U64) ? 0u
                                   : ((dst_dt == TENZZA_DTYPE_U32) ? 1u
                                      : ((dst_dt == TENZZA_DTYPE_U16) ? 2u : 3u));
                good = (a <= TinyV2UnsignedMax(sz));
                out = a;
            } else {
                const double dv = tenzza::runtime::semantics::BitsToDouble(a);
                if (!TinyV2IsFiniteF64(dv)) {
                    good = false;
                } else {
                    const double lo = (dst_dt == TENZZA_DTYPE_I64) ? -9223372036854775808.0
                                      : ((dst_dt == TENZZA_DTYPE_I32) ? -2147483648.0
                                         : ((dst_dt == TENZZA_DTYPE_I16) ? -32768.0 : -128.0));
                    const double hi = -lo;
                    good = (dv >= lo && dv < hi);
                    if (good) {
                        const double rv = rint(dv);
                        out = static_cast<uint64_t>(
                            rv == hi ? SignedMinFor(dst_dt) : static_cast<int64_t>(rv));
                    }
                }
            }
            if (!good) {
                if (is_try) {
                    ok = false;
                    out = 0ULL;
                } else {
                    err = true;
                    ok = false;
                }
            }
            break;
        }
        case TINY2_UNARY_S: {
            if (ins.aux == 0u || ins.aux == 1u) {
                const int64_t sv = static_cast<int64_t>(a);
                if (sv == static_cast<int64_t>(ins.imm)) {
                    err = true;
                    ok = false;
                }
                const int64_t res = (ins.aux == 0u) ? (-sv) : ((sv < 0LL) ? (-sv) : sv);
                out = static_cast<uint64_t>(res);
            } else if (ins.aux == 2u) {
                out = a ^ 0x8000000000000000ULL;
            } else if (ins.aux == 3u) {
                const double dv = fabs(tenzza::runtime::semantics::BitsToDouble(a));
                out = tenzza::runtime::semantics::DoubleToBits(
                    tenzza::runtime::semantics::CanonicalizeNaNF64(dv));
            } else if (ins.aux == 4u) {
                const int64_t sv = static_cast<int64_t>(a);
                const int64_t sg = (sv > 0LL) ? 1LL : ((sv < 0LL) ? -1LL : 0LL);
                out = static_cast<uint64_t>(sg);
            } else {
                const double dv = tenzza::runtime::semantics::BitsToDouble(a);
                if (tenzza::runtime::semantics::IsNaNF64(dv)) {
                    out = 0ULL;
                } else {
                    const int64_t sg = (dv > 0.0) ? 1LL : ((dv < 0.0) ? -1LL : 0LL);
                    out = static_cast<uint64_t>(sg);
                }
            }
            break;
        }
        case TINY2_BITWISE: {
            if (ins.aux == 0u) out = a & b;
            else if (ins.aux == 1u) out = a | b;
            else if (ins.aux == 2u) out = a ^ b;
            else out = (~a) & ins.imm;
            if (ins.aux == 3u && ins.s2 != 0u) {
                if (ins.s2 == 1u) out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(out)));
                else if (ins.s2 == 2u) out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(out)));
                else if (ins.s2 == 4u) out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(out)));
            }
            break;
        }
        case TINY2_MINMAX: {
            if (!v0 && !v1) {
                ok = false;
                out = 0ULL;
            } else if (!v0) {
                ok = true;
                out = b;
            } else if (!v1) {
                ok = true;
                out = a;
            } else {
                ok = true;
                const bool is_least = (ins.aux & 1u) != 0u;
                const uint8_t cls = static_cast<uint8_t>(ins.aux >> 1u);
                bool take_b = false;
                if (cls == 0u) {
                    const int64_t sa = static_cast<int64_t>(a);
                    const int64_t sb = static_cast<int64_t>(b);
                    take_b = is_least ? (sb < sa) : (sa < sb);
                } else if (cls == 1u) {
                    take_b = is_least ? (b < a) : (a < b);
                } else {
                    const double da = tenzza::runtime::semantics::BitsToDouble(a);
                    const double db = tenzza::runtime::semantics::BitsToDouble(b);
                    take_b = is_least ? tenzza::runtime::semantics::DoubleLtDuckDB(db, da)
                                      : tenzza::runtime::semantics::DoubleLtDuckDB(da, db);
                }
                out = take_b ? b : a;
            }
            break;
        }
        case TINY2_IS_DISTINCT: {
            const bool neg = (ins.aux & 1u) != 0u;
            const uint8_t cls = static_cast<uint8_t>(ins.aux >> 1u);
            bool eq = false;
            if (!v0 && !v1) eq = true;
            else if (v0 != v1) eq = false;
            else if (cls == 2u) {
                eq = tenzza::runtime::semantics::DoubleEqDuckDB(
                    tenzza::runtime::semantics::BitsToDouble(a),
                    tenzza::runtime::semantics::BitsToDouble(b));
            } else {
                eq = (a == b);
            }
            out = (neg ? eq : !eq) ? 1ULL : 0ULL;
            ok = true;
            break;
        }
        case TINY2_TEMPORAL: {
            bool tvalid = true;
            EvalTemporal64(ins.aux, ins.s1, ins.s2, a, out, &tvalid);
            ok = tvalid;
            break;
        }
        case TINY2_F64_ROUND_OP: {
            const double dv = tenzza::runtime::semantics::BitsToDouble(a);
            double res = dv;
            if (TinyV2IsFiniteF64(dv)) {
                if (ins.aux == 0u) res = floor(dv);
                else if (ins.aux == 1u) res = ceil(dv);
                else res = trunc(dv);
            }
            out = tenzza::runtime::semantics::DoubleToBits(
                tenzza::runtime::semantics::CanonicalizeNaNF64(res));
            break;
        }
        case TINY2_EPOCH_MS: {
            bool ep_ovf = false;
            EvalEpochMs64(ins.s1, a, out, ep_ovf);
            if (ep_ovf) {
                err = true;
                ok = false;
                break;
            }
            break;
        }
        case TINY2_IN_BITSET64: {
            const uint64_t base = (ins.s1 < kTinyV2MaxDivs) ? p.divs[ins.s1].d : 0ULL;
            const uint64_t diff = a - base;
            const bool in_set = (diff < 64ULL) && (((ins.imm >> diff) & 1ULL) != 0ULL);
            out = ((ins.aux & 1u) != 0u) ? (in_set ? 0ULL : 1ULL) : (in_set ? 1ULL : 0ULL);
            break;
        }
        default:
            need_fallback_out = true;
            return false;
        }

        if ((um & 0x80u) != 0u && emask != 0u) {
            if (use_chosen_err) {
                err = err || e0 || (((emask >> chosen_err_reg) & 1u) != 0u);
            } else if (ins.op == TINY2_NULL_TEST || ins.op == TINY2_NOT) {
                err = err || e0;
            } else {
                err = err || e0 || e1;
            }
        }
        if (err) {
            emask |= static_cast<uint8_t>(1u << ins.dst);
            vmask &= static_cast<uint8_t>(~(1u << ins.dst));
            TinyV2WriteReg(ins.dst, 0ULL, r0, r1, r2, r3, r4, r5, r6, r7);
        } else {
            emask &= static_cast<uint8_t>(~(1u << ins.dst));
            if (ok) {
                vmask |= static_cast<uint8_t>(1u << ins.dst);
                TinyV2WriteReg(ins.dst, out, r0, r1, r2, r3, r4, r5, r6, r7);
            } else {
                vmask &= static_cast<uint8_t>(~(1u << ins.dst));
                TinyV2WriteReg(ins.dst, 0ULL, r0, r1, r2, r3, r4, r5, r6, r7);
            }
        }
    }

    if (((emask >> p.output_reg) & 1u) != 0u) {
        overflow_out = true;
        valid_out = false;
        val_out = 0ULL;
        return false;
    }
    valid_out = ((vmask >> p.output_reg) & 1u) != 0u;
    val_out = valid_out ? TinyV2SelReg(p.output_reg, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL;
    return true;
}

#endif // __CUDACC__ || __HIPCC__

// ============================================================================
// Host Compiler: Lower TenzzaExprProgramDesc -> TinyAluProgV2 (Flat + FIXED_COMP)
// ============================================================================

inline TinyMagicDiv64V2 MakeTinyMagicSigned64V2(int64_t d) {
    TinyMagicDiv64V2 m{};
    const bool neg = (d < 0LL);
    const uint64_t ad = neg ? static_cast<uint64_t>(-d) : static_cast<uint64_t>(d);
    m.d = ad;
    if (ad == 1ULL) {
        m.flags = static_cast<uint8_t>(4u | (neg ? 8u : 0u));
        return m;
    }
    if ((ad & (ad - 1ULL)) == 0ULL) {
        for (uint64_t t = ad; t > 1ULL; t >>= 1u) ++m.shift;
        m.flags = static_cast<uint8_t>(2u | (neg ? 8u : 0u));
        return m;
    }
    constexpr uint64_t kT = 1ULL << 63u;
    const uint64_t anc = kT - 1ULL - (kT % ad);
    uint32_t p = 63u;
    uint64_t q1 = kT / anc, r1 = kT - q1 * anc;
    uint64_t q2 = kT / ad, r2 = kT - q2 * ad;
    uint64_t delta = 0ULL;
    do {
        ++p;
        q1 <<= 1u;
        r1 <<= 1u;
        if (r1 >= anc) {
            ++q1;
            r1 -= anc;
        }
        q2 <<= 1u;
        r2 <<= 1u;
        if (r2 >= ad) {
            ++q2;
            r2 -= ad;
        }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0ULL));
    const int64_t M = static_cast<int64_t>(q2 + 1ULL);
    m.magic = static_cast<uint64_t>(M);
    m.shift = static_cast<uint8_t>(p - 64u);
    m.flags = static_cast<uint8_t>((M < 0LL ? 1u : 0u) | (neg ? 8u : 0u));
    return m;
}

inline bool IsExactF64DivConstV2(double b) {
    if (!std::isfinite(b)) return false;
    const double ab = std::fabs(b);
    if (ab < 1e-100 || ab > 1e100) return false;
    const uint64_t bits = tenzza::runtime::semantics::DoubleToBits(ab);
    uint64_t mant = (bits & ((1ULL << 52u) - 1ULL)) | (1ULL << 52u);
    while ((mant & 1ULL) == 0ULL) mant >>= 1u;
    return mant < (1ULL << 49u);
}

inline bool IsLosslessIntWidenV2(uint8_t s, uint8_t d) {
    if (s == d) return true;
    if (IsSignedIntDType(s) && IsSignedIntDType(d)) return d > s;
    if (IsUnsignedIntDType(s) && IsUnsignedIntDType(d)) return d > s;
    return (s == TENZZA_DTYPE_U8 &&
            (d == TENZZA_DTYPE_I16 || d == TENZZA_DTYPE_I32 || d == TENZZA_DTYPE_I64)) ||
           (s == TENZZA_DTYPE_U16 && (d == TENZZA_DTYPE_I32 || d == TENZZA_DTYPE_I64)) ||
           (s == TENZZA_DTYPE_U32 && d == TENZZA_DTYPE_I64);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
inline bool TryCompileTinyAluProgV2(const TenzzaExprProgramDesc &prog,
                                    const TenzzaColumnView *inputs,
                                    uint32_t num_inputs,
                                    uint64_t row_count,
                                    int32_t device_id,
                                    std::vector<std::shared_ptr<void>> &pins,
                                    TinyAluProgV2 &out,
                                    bool &used_comp_out) {
    out = TinyAluProgV2{};
    used_comp_out = false;
    if (prog.num_instructions == 0u || prog.num_instructions > kTinyV2MaxInstrs ||
        prog.max_live_regs > 8u || prog.output_reg >= 8u ||
        prog.output_dtype > TENZZA_DTYPE_BOOL || num_inputs > kTinyV2MaxInputs ||
        prog.collation_is_non_binary != 0u || (prog.flags & 3u) != 0u) {
        return false;
    }
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (inputs != nullptr && inputs[i].d_indexed_row_ids != nullptr) {
            return false;
        }
    }

    static uint64_t kDummyDstStorage = 0ULL;
    TenzzaColumnView dummy_dst{};
    dummy_dst.dtype = static_cast<int32_t>(prog.output_dtype);
    dummy_dst.row_count = row_count;
    dummy_dst.storage_kind = TENZZA_STORAGE_FLAT;
    dummy_dst.d_data = &kDummyDstStorage;
    ExprProgramMeta meta{};
    uint64_t checked_rows = 0ULL;
    if (ValidateAndAnalyzeProgram(&prog, inputs, num_inputs, nullptr, 0u, &dummy_dst, 8u, false,
                                  meta, checked_rows) != TENZZA_EXPR_OK) {
        return false;
    }
    if (meta.uses_int128 != 0u || meta.uses_varchar != 0u || meta.uses_string_preds != 0u) {
        return false;
    }

    std::vector<std::shared_ptr<void>> local_pins;
    local_pins.reserve(num_inputs);
    bool any_comp = false;
    for (uint32_t c = 0u; c < num_inputs; ++c) {
        if (inputs[c].dtype > TENZZA_DTYPE_BOOL) return false;
        bool col_comp = false;
        if (ResolveCompressedOrFlatCol(inputs[c], row_count, device_id, local_pins, out.cols[c],
                                       col_comp) != TENZZA_EXPR_OK) {
            return false;
        }
        if (col_comp) any_comp = true;
    }

    uint8_t num_divs = 0u;
    auto add_div = [&](const TinyMagicDiv64V2 &md, uint8_t &idx_out) -> bool {
        for (uint8_t i = 0u; i < num_divs; ++i) {
            if (out.divs[i].d == md.d && out.divs[i].magic == md.magic &&
                out.divs[i].shift == md.shift && out.divs[i].flags == md.flags) {
                idx_out = i;
                return true;
            }
        }
        if (num_divs >= kTinyV2MaxDivs) return false;
        idx_out = num_divs;
        out.divs[num_divs++] = md;
        return true;
    };

    bool r_const[8]{};
    bool r_cvalid[8]{};
    uint64_t r_cval[8]{};
    uint8_t r_sf64[8]{};
    uint32_t r_ver[8]{};

    struct InSetTrack {
        bool active = false;
        uint8_t lhs_reg = 0u;
        uint8_t is_not = 0u;
        uint8_t is_unsigned = 0u;
        uint32_t lhs_ver = 0u;
        uint64_t min_raw = 0ULL;
        uint64_t max_raw = 0ULL;
        uint64_t mask = 0ULL;
    };
    InSetTrack r_in[8]{};
    uint64_t bitset_base[kTinyV2MaxInstrs]{};
    bool bitset_zero_ok[kTinyV2MaxInstrs]{};
    TinyAluInstrV2 raw_instrs[kTinyV2MaxInstrs]{};
    bool has_dec_div = false;
    bool any_bitset_fused = false;

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        if (ins.dst_reg >= 8u || ins.result_type > TENZZA_DTYPE_BOOL) return false;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc];
        const uint8_t s1_dt = meta.src1_dtype[pc];
        const uint8_t dt = ins.result_type;

        TinyAluInstrV2 ti{};
        ti.dst = dst;
        ti.s0 = s0;
        ti.s1 = s1;
        ti.s2 = s2;

        bool dst_const = false;
        bool dst_cvalid = false;
        uint64_t dst_cval = 0ULL;
        uint8_t dst_sf64 = 0u;
        InSetTrack dst_in{};

        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN:
            if (s0 >= num_inputs) return false;
            ti.op = TINY2_COL;
            break;
        case TENZZA_EOP_CONSTANT:
            EvalConstScalar64(ins, dst_cval, dst_cvalid);
            ti.op = TINY2_CONST;
            ti.imm = dst_cval;
            ti.aux = dst_cvalid ? 1u : 0u;
            dst_const = true;
            if (dt == TENZZA_DTYPE_F64 && dst_cvalid) {
                const double dv = tenzza::runtime::semantics::BitsToDouble(dst_cval);
                if (dv == 0.0 || (std::fabs(dv) >= 1e-100 && std::fabs(dv) <= 1e100)) {
                    dst_sf64 = 1u;
                }
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (s0 >= 8u) return false;
            ti.op = TINY2_MOV;
            ti.use_mask = 1u;
            dst_const = r_const[s0];
            dst_cval = r_cval[s0];
            dst_cvalid = r_cvalid[s0];
            dst_sf64 = r_sf64[s0];
            dst_in = r_in[s0];
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
            if (s0 >= 8u || s1 >= 8u || ins.aux_u8 != 0u) return false;
            ti.use_mask = 3u;
            if (IsSignedIntDType(dt)) {
                ti.op = (ins.opcode == TENZZA_EOP_ADD)
                            ? TINY2_ADD_S
                            : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? TINY2_SUB_S : TINY2_MUL_S);
                ti.aux = (dt == TENZZA_DTYPE_I64)
                             ? 0u
                             : ((dt == TENZZA_DTYPE_I32) ? 1u
                                : ((dt == TENZZA_DTYPE_I16) ? 2u : 3u));
            } else if (IsUnsignedIntDType(dt)) {
                ti.op = (ins.opcode == TENZZA_EOP_ADD)
                            ? TINY2_ADD_U
                            : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? TINY2_SUB_U : TINY2_MUL_U);
                ti.aux = (dt == TENZZA_DTYPE_U64)
                             ? 0u
                             : ((dt == TENZZA_DTYPE_U32) ? 1u
                                : ((dt == TENZZA_DTYPE_U16) ? 2u : 3u));
            } else if (dt == TENZZA_DTYPE_F64) {
                ti.op = TINY2_F64_ARITH;
                ti.aux = (ins.opcode == TENZZA_EOP_ADD)
                             ? 0u
                             : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? 1u : 2u);
                if (r_sf64[s0] == 1u && r_sf64[s1] == 1u) dst_sf64 = 2u;
            } else {
                return false;
            }
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: {
            if (s0 >= 8u || s1 >= 8u) return false;
            const uint32_t w = ResolveDecimalWidth(ins.aux_u8, ins.imm_i64,
                                                   (dt == TENZZA_DTYPE_I32) ? 9u : 18u);
            if (w == 0u || w > 18u) return false;
            uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
            if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
                ma = static_cast<uint64_t>(INT32_MAX);
            }
            ti.op = (ins.opcode == TENZZA_EOP_DECIMAL_ADD)
                        ? TINY2_ADD_S
                        : ((ins.opcode == TENZZA_EOP_DECIMAL_SUBTRACT) ? TINY2_SUB_S : TINY2_MUL_S);
            ti.aux = 4u;
            ti.imm = ma;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_DIVIDE: {
            if (s0 >= 8u || s1 >= 8u || dt != TENZZA_DTYPE_F64 || s0_dt != TENZZA_DTYPE_F64 ||
                s1_dt != TENZZA_DTYPE_F64) {
                return false;
            }
            ti.use_mask = 3u;
            if (r_const[s1] && r_cvalid[s1] && r_sf64[s0] != 0u) {
                const double b = tenzza::runtime::semantics::BitsToDouble(r_cval[s1]);
                if (IsExactF64DivConstV2(b)) {
                    TinyMagicDiv64V2 fd{};
                    fd.d = r_cval[s1];
                    uint8_t didx = 0u;
                    if (!add_div(fd, didx)) return false;
                    ti.op = TINY2_F64_DIV_K;
                    ti.aux = didx;
                    ti.imm = tenzza::runtime::semantics::DoubleToBits(1.0 / b);
                    break;
                }
            }
            ti.op = TINY2_F64_ARITH;
            ti.aux = 3u;
            break;
        }
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD: {
            if (s0 >= 8u || s1 >= 8u || !IsSignedIntDType(dt) || !r_const[s1] || !r_cvalid[s1]) {
                return false;
            }
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            if (d == 0LL || d == INT64_MIN || d == -1LL) return false;
            uint8_t didx = 0u;
            if (!add_div(MakeTinyMagicSigned64V2(d), didx)) return false;
            ti.op = (ins.opcode == TENZZA_EOP_INT_DIV) ? TINY2_SDIV_K : TINY2_SMOD_K;
            ti.aux = didx;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_DECIMAL_DIV: {
            if (s0 >= 8u || s1 >= 8u ||
                (dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_I32) ||
                !r_const[s1] || !r_cvalid[s1]) {
                return false;
            }
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            if (d == 0LL || d == INT64_MIN || d == -1LL) return false;
            if (ins.imm_i64 < 0LL || ins.imm_i64 > 18LL) return false;
            const uint32_t scale = static_cast<uint32_t>(ins.imm_i64);
            const uint32_t w = ResolveDecimalWidth(ins.aux_u8, 0LL,
                                                   (dt == TENZZA_DTYPE_I32) ? 9u : 18u);
            if (w == 0u || w > 18u) return false;
            uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
            if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
                ma = static_cast<uint64_t>(INT32_MAX);
            }
            uint8_t didx = 0u;
            if (!add_div(MakeTinyMagicSigned64V2(d), didx)) return false;
            ti.op = TINY2_DEC64_DIV_K;
            ti.s1 = didx;
            ti.s2 = (dt == TENZZA_DTYPE_I32) ? 1u : 0u;
            ti.aux = static_cast<uint8_t>(scale);
            ti.imm = ma;
            ti.use_mask = 1u;
            has_dec_div = true;
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
            if (s0 >= 8u || s1 >= 8u || s0_dt != s1_dt) return false;
            ti.use_mask = 3u;
            ti.aux = static_cast<uint8_t>(ins.opcode - TENZZA_EOP_EQUAL);
            if (IsSignedIntDType(s0_dt)) ti.op = TINY2_CMP_S;
            else if (IsUnsignedIntDType(s0_dt) || s0_dt == TENZZA_DTYPE_BOOL) ti.op = TINY2_CMP_U;
            else if (s0_dt == TENZZA_DTYPE_F64) ti.op = TINY2_CMP_F64;
            else return false;
            if ((ti.op == TINY2_CMP_S || (ti.op == TINY2_CMP_U && s0_dt != TENZZA_DTYPE_BOOL)) &&
                (ti.aux == 0u || ti.aux == 1u)) {
                const bool c0 = r_const[s0] && r_cvalid[s0];
                const bool c1 = r_const[s1] && r_cvalid[s1];
                if (c0 != c1) {
                    const uint8_t lhs_r = c0 ? s1 : s0;
                    const uint8_t c_r = c0 ? s0 : s1;
                    dst_in.active = true;
                    dst_in.lhs_reg = lhs_r;
                    dst_in.is_not = (ti.aux == 1u) ? 1u : 0u;
                    dst_in.is_unsigned = (ti.op == TINY2_CMP_U) ? 1u : 0u;
                    dst_in.lhs_ver = r_ver[lhs_r];
                    dst_in.min_raw = r_cval[c_r];
                    dst_in.max_raw = r_cval[c_r];
                    dst_in.mask = 1ULL;
                }
            }
            break;
        }
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR: {
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = (ins.opcode == TENZZA_EOP_AND) ? TINY2_AND : TINY2_OR;
            ti.use_mask = 0x80u;
            raw_instrs[pc] = ti;
            const uint8_t want_not = (ins.opcode == TENZZA_EOP_AND) ? 1u : 0u;
            if (r_in[s0].active && r_in[s1].active &&
                r_in[s0].lhs_reg == r_in[s1].lhs_reg &&
                r_in[s0].lhs_ver == r_in[s1].lhs_ver &&
                r_ver[r_in[s0].lhs_reg] == r_in[s0].lhs_ver &&
                r_in[s0].is_not == want_not && r_in[s1].is_not == want_not &&
                r_in[s0].is_unsigned == r_in[s1].is_unsigned) {
                const bool is_u = (r_in[s0].is_unsigned != 0u);
                uint64_t new_min = 0ULL;
                uint64_t new_max = 0ULL;
                if (is_u) {
                    new_min = (r_in[s0].min_raw < r_in[s1].min_raw) ? r_in[s0].min_raw
                                                                    : r_in[s1].min_raw;
                    new_max = (r_in[s0].max_raw > r_in[s1].max_raw) ? r_in[s0].max_raw
                                                                    : r_in[s1].max_raw;
                } else {
                    const int64_t mn0 = static_cast<int64_t>(r_in[s0].min_raw);
                    const int64_t mx0 = static_cast<int64_t>(r_in[s0].max_raw);
                    const int64_t mn1 = static_cast<int64_t>(r_in[s1].min_raw);
                    const int64_t mx1 = static_cast<int64_t>(r_in[s1].max_raw);
                    new_min = static_cast<uint64_t>((mn0 < mn1) ? mn0 : mn1);
                    new_max = static_cast<uint64_t>((mx0 > mx1) ? mx0 : mx1);
                }
                const uint64_t span = new_max - new_min;
                if (span < 64ULL) {
                    const uint32_t sh0 = static_cast<uint32_t>(r_in[s0].min_raw - new_min);
                    const uint32_t sh1 = static_cast<uint32_t>(r_in[s1].min_raw - new_min);
                    const uint64_t merged_mask = (r_in[s0].mask << sh0) | (r_in[s1].mask << sh1);
                    const bool zero_ok =
                        is_u ? (new_max < 64ULL)
                             : (static_cast<int64_t>(new_min) >= 0LL &&
                                static_cast<int64_t>(new_max) < 64LL);
                    ti.op = TINY2_IN_BITSET64;
                    ti.s0 = r_in[s0].lhs_reg;
                    ti.s1 = 0xFFu;
                    ti.s2 = 0u;
                    ti.aux = want_not;
                    ti.use_mask = 1u;
                    ti.imm = merged_mask;
                    bitset_base[pc] = new_min;
                    bitset_zero_ok[pc] = zero_ok;
                    dst_in = r_in[s0];
                    dst_in.min_raw = new_min;
                    dst_in.max_raw = new_max;
                    dst_in.mask = merged_mask;
                    any_bitset_fused = true;
                }
            }
            break;
        }
        case TENZZA_EOP_NOT:
            if (s0 >= 8u) return false;
            ti.op = TINY2_NOT;
            ti.use_mask = 1u;
            raw_instrs[pc] = ti;
            if (r_in[s0].active && r_ver[r_in[s0].lhs_reg] == r_in[s0].lhs_ver) {
                const uint64_t span = r_in[s0].max_raw - r_in[s0].min_raw;
                if (span < 64ULL) {
                    const bool is_u = (r_in[s0].is_unsigned != 0u);
                    const bool zero_ok =
                        is_u ? (r_in[s0].max_raw < 64ULL)
                             : (static_cast<int64_t>(r_in[s0].min_raw) >= 0LL &&
                                static_cast<int64_t>(r_in[s0].max_raw) < 64LL);
                    ti.op = TINY2_IN_BITSET64;
                    ti.s0 = r_in[s0].lhs_reg;
                    ti.s1 = 0xFFu;
                    ti.s2 = 0u;
                    ti.aux = static_cast<uint8_t>(r_in[s0].is_not ^ 1u);
                    ti.use_mask = 1u;
                    ti.imm = r_in[s0].mask;
                    bitset_base[pc] = r_in[s0].min_raw;
                    bitset_zero_ok[pc] = zero_ok;
                    dst_in = r_in[s0];
                    dst_in.is_not = ti.aux;
                    any_bitset_fused = true;
                }
            }
            break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
            if (s0 >= 8u) return false;
            ti.op = TINY2_NULL_TEST;
            ti.aux = (ins.opcode == TENZZA_EOP_IS_NULL) ? 0u : 1u;
            ti.use_mask = 0x80u;
            break;
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            if (s0 >= 8u) return false;
            ti.op = TINY2_NULL_TEST;
            ti.aux = static_cast<uint8_t>(2u + (ins.opcode - TENZZA_EOP_IS_TRUE));
            ti.use_mask = 0x80u;
            break;
        case TENZZA_EOP_CASE_WHEN:
            if (s0 >= 8u || s1 >= 8u || s2 >= 8u) return false;
            ti.op = TINY2_CASE;
            ti.use_mask = 0x80u;
            if (r_sf64[s1] != 0u && r_sf64[s2] != 0u) dst_sf64 = std::max(r_sf64[s1], r_sf64[s2]);
            break;
        case TENZZA_EOP_COALESCE:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = TINY2_COALESCE;
            ti.use_mask = 0x80u;
            if (r_sf64[s0] != 0u && r_sf64[s1] != 0u) dst_sf64 = std::max(r_sf64[s0], r_sf64[s1]);
            break;
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            if (s0 >= 8u) return false;
            ti.op = TINY2_UNARY_S;
            ti.use_mask = 1u;
            if (IsSignedIntDType(dt)) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 0u : 1u;
                ti.imm = static_cast<uint64_t>(SignedMinFor(dt));
            } else if (dt == TENZZA_DTYPE_F64) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 2u : 3u;
                dst_sf64 = r_sf64[s0];
            } else {
                return false;
            }
            break;
        case TENZZA_EOP_SIGN:
            if (s0 >= 8u) return false;
            ti.op = TINY2_UNARY_S;
            ti.use_mask = 1u;
            if (IsSignedIntDType(s0_dt)) ti.aux = 4u;
            else if (s0_dt == TENZZA_DTYPE_F64) ti.aux = 5u;
            else return false;
            break;
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
            if (s0 >= 8u || dt != TENZZA_DTYPE_F64 || s0_dt != TENZZA_DTYPE_F64) return false;
            ti.op = TINY2_F64_ROUND_OP;
            ti.aux = (ins.opcode == TENZZA_EOP_FLOOR)
                         ? 0u
                         : ((ins.opcode == TENZZA_EOP_CEIL) ? 1u : 2u);
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
            if (s0 >= 8u || s1 >= 8u || !IsIntegerDType(dt)) return false;
            ti.op = TINY2_BITWISE;
            ti.aux = static_cast<uint8_t>(ins.opcode - TENZZA_EOP_BIT_AND);
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_BIT_NOT: {
            if (s0 >= 8u || !IsIntegerDType(dt)) return false;
            ti.op = TINY2_BITWISE;
            ti.aux = 3u;
            ti.use_mask = 1u;
            const uint8_t bw = FixedDTypeByteWidth(dt);
            ti.imm = (bw == 1u) ? 0xFFULL
                     : ((bw == 2u) ? 0xFFFFULL
                        : ((bw == 4u) ? 0xFFFFFFFFULL : 0xFFFFFFFFFFFFFFFFULL));
            ti.s2 = IsSignedIntDType(dt) ? bw : 0u;
            break;
        }
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST: {
            if (s0 >= 8u || s1 >= 8u) return false;
            uint8_t cls = 0u;
            if (IsSignedIntDType(dt)) cls = 0u;
            else if (IsUnsignedIntDType(dt) || dt == TENZZA_DTYPE_BOOL) cls = 1u;
            else if (dt == TENZZA_DTYPE_F64) cls = 2u;
            else return false;
            ti.op = TINY2_MINMAX;
            ti.aux = static_cast<uint8_t>((cls << 1u) | (ins.opcode == TENZZA_EOP_LEAST ? 1u : 0u));
            ti.use_mask = 0x80u;
            break;
        }
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            if (s0 >= 8u || s1 >= 8u || s0_dt != s1_dt) return false;
            uint8_t cls = 0u;
            if (IsSignedIntDType(s0_dt)) cls = 0u;
            else if (IsUnsignedIntDType(s0_dt) || s0_dt == TENZZA_DTYPE_BOOL) cls = 1u;
            else if (s0_dt == TENZZA_DTYPE_F64) cls = 2u;
            else return false;
            ti.op = TINY2_IS_DISTINCT;
            ti.aux = static_cast<uint8_t>((cls << 1u) |
                                          (ins.opcode == TENZZA_EOP_IS_NOT_DISTINCT_FROM ? 1u : 0u));
            ti.use_mask = 0x80u;
            break;
        }
        case TENZZA_EOP_EPOCH_MS:
            if (s0 >= 8u || (s0_dt != TENZZA_DTYPE_I32 && s0_dt != TENZZA_DTYPE_I64)) return false;
            ti.op = TINY2_EPOCH_MS;
            ti.s1 = s0_dt;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (s0 >= 8u) return false;
            const bool is_try = (ins.opcode == TENZZA_EOP_TRY_CAST);
            if (is_try && ins.aux_u8 != 0u) return false;
            ti.use_mask = 1u;
            if ((ins.flags & cast::kLogicalCast) != 0u) {
                const auto sp = cast::Decode(ins.imm_u64);
                if (sp.src >= cast::DATE || sp.dst >= cast::DATE) return false;
                if (sp.src == cast::DECIMAL && dt == TENZZA_DTYPE_F64 && sp.src_scale <= 18u) {
                    const int64_t div_i =
                        static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(sp.src_scale));
                    dst_sf64 = 1u;
                    uint8_t didx = 0u;
                    if (sp.src_scale > 0u && !add_div(MakeTinyMagicSigned64V2(div_i), didx)) {
                        return false;
                    }
                    ti.op = TINY2_CAST_DEC_F64;
                    ti.s1 = (sp.src_scale > 0u) ? 1u : 0u;
                    ti.aux = didx;
                    ti.imm = tenzza::runtime::semantics::DoubleToBits(
                        1.0 / static_cast<double>(div_i));
                } else if (sp.dst == cast::DECIMAL && !IsFloatDType(s0_dt) &&
                           s0_dt != TENZZA_DTYPE_BOOL && sp.src_scale <= sp.dst_scale &&
                           sp.dst_width >= 1u && sp.dst_width <= 18u) {
                    const uint32_t diff = static_cast<uint32_t>(sp.dst_scale - sp.src_scale);
                    const uint64_t scale_m =
                        (diff > 18u) ? 0ULL : tenzza::runtime::semantics::Pow10U64(diff);
                    const int64_t lim_i =
                        static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(sp.dst_width));
                    TinyMagicDiv64V2 lim{};
                    lim.d = static_cast<uint64_t>(lim_i);
                    uint8_t didx = 0u;
                    if (!add_div(lim, didx)) return false;
                    ti.op = TINY2_CAST_INT_DEC;
                    ti.s1 = IsUnsignedIntDType(s0_dt) ? 1u : 0u;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.aux = didx;
                    ti.imm = scale_m;
                } else if (sp.src == cast::DECIMAL && sp.dst == cast::NUMBER &&
                           dt == TENZZA_DTYPE_I64 && sp.src_scale == 0u) {
                    ti.op = TINY2_MOV;
                } else {
                    return false;
                }
            } else {
                if (IsLosslessIntWidenV2(s0_dt, dt)) {
                    ti.op = TINY2_MOV;
                } else if (dt == TENZZA_DTYPE_F64) {
                    ti.op = TINY2_CAST_TO_F64;
                    if (IsSignedIntDType(s0_dt)) { ti.aux = 0u; dst_sf64 = 1u; }
                    else if (IsUnsignedIntDType(s0_dt)) { ti.aux = 1u; dst_sf64 = 1u; }
                    else if (s0_dt == TENZZA_DTYPE_F32) ti.aux = 2u;
                    else if (s0_dt == TENZZA_DTYPE_BOOL) { ti.aux = 3u; dst_sf64 = 1u; }
                    else return false;
                } else if (IsSignedIntDType(dt) || IsUnsignedIntDType(dt)) {
                    ti.op = TINY2_CAST_INT_CHK;
                    ti.s1 = dt;
                    ti.s2 = is_try ? 1u : 0u;
                    if (IsSignedIntDType(s0_dt) && IsSignedIntDType(dt)) ti.aux = 0u;
                    else if (IsUnsignedIntDType(s0_dt) && IsSignedIntDType(dt)) ti.aux = 1u;
                    else if (IsSignedIntDType(s0_dt) && IsUnsignedIntDType(dt)) ti.aux = 2u;
                    else if (IsUnsignedIntDType(s0_dt) && IsUnsignedIntDType(dt)) ti.aux = 3u;
                    else if (s0_dt == TENZZA_DTYPE_F64 && IsSignedIntDType(dt)) ti.aux = 4u;
                    else return false;
                } else {
                    return false;
                }
            }
            break;
        }
        default:
            if (IsTemporalOpcode(ins.opcode)) {
                if (s0 >= 8u) return false;
                ti.op = TINY2_TEMPORAL;
                ti.s1 = s0_dt;
                ti.s2 = dt;
                ti.aux = ins.opcode;
                ti.use_mask = 1u;
                break;
            }
            return false;
        }

        if (ti.op != TINY2_IN_BITSET64) {
            raw_instrs[pc] = ti;
        }
        out.instrs[pc] = ti;
        r_const[dst] = dst_const;
        r_cvalid[dst] = dst_cvalid;
        r_cval[dst] = dst_cval;
        r_sf64[dst] = dst_sf64;
        r_in[dst] = dst_in;
        r_ver[dst] += 1u;
    }

    uint16_t final_num_instrs = prog.num_instructions;
    if (any_bitset_fused) {
        bool keep[kTinyV2MaxInstrs]{};
        uint8_t live = static_cast<uint8_t>(1u << prog.output_reg);
        for (int32_t pc = static_cast<int32_t>(prog.num_instructions) - 1; pc >= 0; --pc) {
            const TinyAluInstrV2 &ti = out.instrs[pc];
            const bool pure_dce =
                (ti.op == TINY2_CONST || ti.op == TINY2_CMP_S || ti.op == TINY2_CMP_U ||
                 ti.op == TINY2_OR || ti.op == TINY2_AND || ti.op == TINY2_IN_BITSET64);
            if (!has_dec_div && pure_dce && ((live >> ti.dst) & 1u) == 0u) {
                keep[pc] = false;
                continue;
            }
            keep[pc] = true;
            live &= static_cast<uint8_t>(~(1u << ti.dst));
            switch (ti.op) {
            case TINY2_COL:
            case TINY2_CONST:
                break;
            case TINY2_MOV:
            case TINY2_NOT:
            case TINY2_NULL_TEST:
            case TINY2_CAST_INT_DEC:
            case TINY2_CAST_DEC_F64:
            case TINY2_CAST_TO_F64:
            case TINY2_CAST_INT_CHK:
            case TINY2_UNARY_S:
            case TINY2_TEMPORAL:
            case TINY2_F64_ROUND_OP:
            case TINY2_DEC64_DIV_K:
            case TINY2_EPOCH_MS:
            case TINY2_IN_BITSET64:
                live |= static_cast<uint8_t>(1u << ti.s0);
                break;
            case TINY2_BITWISE:
                live |= static_cast<uint8_t>(1u << ti.s0);
                if (ti.aux != 3u) live |= static_cast<uint8_t>(1u << ti.s1);
                break;
            case TINY2_CASE:
                live |= static_cast<uint8_t>(1u << ti.s0);
                live |= static_cast<uint8_t>(1u << ti.s1);
                live |= static_cast<uint8_t>(1u << ti.s2);
                break;
            default:
                live |= static_cast<uint8_t>(1u << ti.s0);
                live |= static_cast<uint8_t>(1u << ti.s1);
                break;
            }
        }
        bool divs_ok = true;
        TinyAluInstrV2 compacted[kTinyV2MaxInstrs]{};
        uint16_t out_pc = 0u;
        const uint8_t saved_num_divs = num_divs;
        for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
            if (!keep[pc]) continue;
            TinyAluInstrV2 ci = out.instrs[pc];
            if (ci.op == TINY2_IN_BITSET64) {
                if (bitset_zero_ok[pc]) {
                    ci.s1 = 0xFFu;
                    ci.imm <<= static_cast<uint32_t>(bitset_base[pc]);
                } else {
                    TinyMagicDiv64V2 bd{};
                    bd.d = bitset_base[pc];
                    bd.flags = 0x80u;
                    uint8_t bidx = 0u;
                    if (!add_div(bd, bidx)) {
                        divs_ok = false;
                        break;
                    }
                    ci.s1 = bidx;
                }
            }
            compacted[out_pc++] = ci;
        }
        if (divs_ok) {
            for (uint16_t pc = 0u; pc < out_pc; ++pc) out.instrs[pc] = compacted[pc];
            final_num_instrs = out_pc;
        } else {
            num_divs = saved_num_divs;
            for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
                out.instrs[pc] = raw_instrs[pc];
            }
        }
    }

    out.num_instrs = final_num_instrs;
    out.num_inputs = static_cast<uint8_t>(num_inputs);
    out.output_reg = prog.output_reg;
    out.output_dtype = prog.output_dtype;
    out.has_compressed = any_comp ? 1u : 0u;
    out.active = 1u;
    used_comp_out = any_comp;
    for (auto &p_ref : local_pins) pins.push_back(std::move(p_ref));
    return true;
}

#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::expr::tiny
