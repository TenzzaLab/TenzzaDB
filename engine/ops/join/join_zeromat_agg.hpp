// SPDX-License-Identifier: Apache-2.0
// Zero-materialization Probe -> Expr -> Agg sink (ungrouped & grouped) with
// portable block-level register + shared-memory pre-aggregation (__syncthreads(),
// wave32/wave64 safe), TinyAlu V2 inline expressions, and ShortStrKey128 group keys.
// Included inside namespace tenzza::join::core.
#pragma once

} // namespace tenzza::join::core

#include "expr/tiny_alu_device.hpp"
#include "ops/fusion_axes.hpp"

namespace tenzza::join::core {

struct ZeroMatAggSlot { uint64_t val_lo; int64_t val_hi; uint64_t count; };
struct alignas(64) ZeroMatGroupSlot {
    uint64_t hash64;
    uint64_t inline_key0;
    uint32_t state, group_id;
    int32_t rep_rows[kMaxTablesInChain];
    uint8_t inline_key0_null, _pad[3];
};
static_assert(sizeof(ZeroMatGroupSlot) == 64u, "ZeroMatGroupSlot must remain 64 bytes");
struct ZeroMatKeySpecDev {
    uint32_t col_idx;
    uint8_t is_expr, dtype, tiny_tbl_idx, _pad;
    const InlineExprBundle *expr;
    const tenzza::expr::tiny::TinyAluProgV2 *tiny_expr;
};
enum ZeroMatFastExprKind : uint8_t {
    kZmFastExprNone = 0u,
    kZmFastExprCoalesceColConst = 1u,
    kZmFastExprWidenCastCol = 2u,
    kZmFastExprConst = 3u,
    kZmFastExprCaseNullConst = 4u,
};
struct ZeroMatAggSpecDev {
    int32_t agg_op; uint32_t col_idx; uint8_t in_dt, out_dt, has_expr, has_fmask;
    uint8_t fast_expr_kind, fast_const_valid, fast_const2_valid, fast_negate_null;
    uint64_t fast_const_val;
    uint64_t fast_const2_val;
    const uint64_t *fmask; const InlineExprBundle *expr;
    const tenzza::expr::tiny::TinyAluProgV2 *tiny_expr;
    uint8_t tiny_tbl_idx, _pad_tiny[7];
};
struct ZeroMatAggCtxDev {
    uint32_t num_tables, num_keys, num_aggs;
    uint64_t group_cap, ht_mask;
    const MultiTableColDev *cols;
    const JoinKeyColumnDevice *raw_kcols;
    const uint8_t *raw_ktbl;
    const ZeroMatKeySpecDev *keys;
    const ZeroMatAggSpecDev *aggs;
    const uint64_t *global_fmask;
    ZeroMatGroupSlot *gslots;
    int32_t *greps;
    ZeroMatAggSlot *states;
    uint32_t *num_groups, *cap_err, *ovf_flag;
    uint64_t *gslot_key1;
    uint8_t use_short_str_key0;
    uint8_t _pad_ss[7];
};

constexpr uint32_t kZeroMatMaxRegAggs = 8u;

__device__ inline uint64_t ScalarToOrderKey(uint8_t dt, uint64_t r) {
    if (tenzza::expr::IsSignedIntDType(dt)) return r ^ 0x8000000000000000ULL;
    if (dt == TENZZA_DTYPE_F32) return tenzza::runtime::semantics::FloatTotalOrderKey(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(r)));
    if (dt == TENZZA_DTYPE_F64) return tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(r));
    return r;
}
__device__ inline uint64_t ScalarToMinMaxOrderKey(uint8_t dt, uint64_t r) {
    if (tenzza::expr::IsSignedIntDType(dt)) return r ^ 0x8000000000000000ULL;
    if (dt == TENZZA_DTYPE_F32) return tenzza::runtime::semantics::FloatSignPreservingOrderKey(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(r)));
    if (dt == TENZZA_DTYPE_F64) return tenzza::runtime::semantics::DoubleSignPreservingOrderKey(tenzza::runtime::semantics::BitsToDouble(r));
    return r;
}
__device__ inline uint64_t OrderKeyToScalar(uint8_t dt, uint64_t k) {
    if (tenzza::expr::IsSignedIntDType(dt)) return k ^ 0x8000000000000000ULL;
    if (dt == TENZZA_DTYPE_F32) return tenzza::runtime::semantics::FloatToBits(tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(k)));
    if (dt == TENZZA_DTYPE_F64) return tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::prim::CanonicalOrderKeyToDouble(k));
    return k;
}

__device__ __forceinline__ bool ZmIsFloatDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

__device__ __forceinline__ uint64_t ZmCanonOrderKey(uint8_t dt, uint64_t k) {
    if (dt == TENZZA_DTYPE_F32 && k == 0x7FFFFFFFULL) return 0x80000000ULL;
    if (dt == TENZZA_DTYPE_F64 && k == 0x7FFFFFFFFFFFFFFFULL) return 0x8000000000000000ULL;
    return k;
}

__device__ __forceinline__ bool ZmIsZeroOrderKey(uint8_t dt, uint64_t k) {
    if (dt == TENZZA_DTYPE_F32) return k == 0x7FFFFFFFULL || k == 0x80000000ULL;
    if (dt == TENZZA_DTYPE_F64) return k == 0x7FFFFFFFFFFFFFFFULL || k == 0x8000000000000000ULL;
    return false;
}

__device__ __forceinline__ uint64_t ZmZeroOrderKeyFromTag(uint8_t dt, uint64_t tag) {
    const bool is_neg0 = ((tag & 1ULL) != 0ULL);
    if (dt == TENZZA_DTYPE_F32) return is_neg0 ? 0x7FFFFFFFULL : 0x80000000ULL;
    return is_neg0 ? 0x7FFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
}

__device__ __forceinline__ uint64_t ZmMakeZeroTag(uint8_t dt, uint64_t sv, const int32_t *rids,
                                                  uint32_t num_tables) {
    bool is_zero = false;
    bool is_neg0 = false;
    if (dt == TENZZA_DTYPE_F32) {
        const uint32_t b = static_cast<uint32_t>(sv);
        is_zero = ((b & 0x7FFFFFFFu) == 0u);
        is_neg0 = ((b & 0x80000000u) != 0u);
    } else if (dt == TENZZA_DTYPE_F64) {
        is_zero = ((sv & 0x7FFFFFFFFFFFFFFFULL) == 0ULL);
        is_neg0 = ((sv & 0x8000000000000000ULL) != 0ULL);
    }
    if (!is_zero) return 0ULL;
    const int32_t prow = (num_tables > 0u) ? rids[num_tables - 1u] : 0;
    const int32_t brow = (num_tables > 1u) ? rids[0] : 0;
    const uint64_t p_ord = (prow >= 0) ? static_cast<uint64_t>(prow) : 0x3FFFFFFFULL;
    const uint64_t b_ord = (brow >= 0) ? (static_cast<uint64_t>(brow) & 0xFFFFFFULL) : 0xFFFFFFULL;
    const uint64_t row_ord = (p_ord << 24u) | b_ord;
    constexpr uint64_t kMaxOrd = 0x3FFFFFFFFFFFFFFFULL;
    return ((kMaxOrd - (row_ord & kMaxOrd)) << 2u) | (is_neg0 ? 3ULL : 2ULL);
}

__device__ __forceinline__ void ZmCombineMinMaxLocal(bool is_min, uint8_t dt,
                                                     uint64_t &dst_lo, uint64_t &dst_tag,
                                                     uint64_t cand_lo, uint64_t cand_tag) {
    if (cand_tag > dst_tag) dst_tag = cand_tag;
    if (!ZmIsFloatDType(dt)) {
        if (is_min ? (cand_lo < dst_lo) : (cand_lo > dst_lo)) dst_lo = cand_lo;
        return;
    }
    const uint64_t ck = ZmCanonOrderKey(dt, cand_lo);
    const uint64_t dk = ZmCanonOrderKey(dt, dst_lo);
    if (is_min ? (ck < dk) : (ck > dk)) {
        dst_lo = (ZmIsZeroOrderKey(dt, cand_lo) && dst_tag >= 2ULL)
                     ? ZmZeroOrderKeyFromTag(dt, dst_tag)
                     : cand_lo;
    } else if (ck == dk && ZmIsZeroOrderKey(dt, dk) && dst_tag >= 2ULL) {
        dst_lo = ZmZeroOrderKeyFromTag(dt, dst_tag);
    }
}

__device__ __forceinline__ void ZmAtomicMergeMinMax(bool is_min, uint8_t dt,
                                                    uint64_t *dst_lo_ptr, int64_t *dst_hi_ptr,
                                                    uint64_t cand_lo, uint64_t cand_tag) {
    if (!ZmIsFloatDType(dt)) {
        if (is_min) AtomicExtremumU64<true>(dst_lo_ptr, cand_lo);
        else AtomicExtremumU64<false>(dst_lo_ptr, cand_lo);
        return;
    }
    auto *u_hi = reinterpret_cast<U64 *>(dst_hi_ptr);
    uint64_t best_tag = static_cast<uint64_t>(*reinterpret_cast<const volatile U64 *>(u_hi));
    if (cand_tag > best_tag) {
        atomicMax(u_hi, static_cast<U64>(cand_tag));
        __threadfence();
        best_tag = static_cast<uint64_t>(*reinterpret_cast<const volatile U64 *>(u_hi));
        if (cand_tag > best_tag) best_tag = cand_tag;
    }
    const uint64_t eff_cand =
        (ZmIsZeroOrderKey(dt, cand_lo) && best_tag >= 2ULL)
            ? ZmZeroOrderKeyFromTag(dt, best_tag)
            : cand_lo;
    const uint64_t ck = ZmCanonOrderKey(dt, eff_cand);
    auto *u_lo = reinterpret_cast<U64 *>(dst_lo_ptr);
    uint64_t cur = static_cast<uint64_t>(*reinterpret_cast<const volatile U64 *>(u_lo));
    for (;;) {
        const uint64_t dk = ZmCanonOrderKey(dt, cur);
        uint64_t want = cur;
        if (is_min ? (ck < dk) : (ck > dk)) {
            want = eff_cand;
        } else if (ck == dk && ZmIsZeroOrderKey(dt, dk)) {
            const uint64_t live_tag =
                static_cast<uint64_t>(*reinterpret_cast<const volatile U64 *>(u_hi));
            if (live_tag >= 2ULL) want = ZmZeroOrderKeyFromTag(dt, live_tag);
        }
        if (want == cur) break;
        const uint64_t prev = static_cast<uint64_t>(
            atomicCAS(u_lo, static_cast<U64>(cur), static_cast<U64>(want)));
        if (prev == cur) break;
        cur = prev;
    }
}
__device__ inline uint64_t HashStrSlice(const tenzza::expr::ExprStrSlice &sl) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < sl.len; ++i) { h ^= sl.ptr[i]; h *= 0x100000001B3ULL; }
    return SplitMix64(h ^ (static_cast<uint64_t>(sl.len) << 32u));
}

__device__ __forceinline__ bool IsZeroMatInlineFixedKey(const ZeroMatAggCtxDev &c) {
    if (c.num_keys != 1u) return false;
    if (c.keys[0].is_expr != 0u) {
        return c.keys[0].expr != nullptr && c.keys[0].dtype != TENZZA_DTYPE_VARCHAR &&
               c.keys[0].dtype != TENZZA_DTYPE_I128;
    }
    const int32_t dt = c.raw_kcols[0].dtype;
    return dt != TENZZA_DTYPE_VARCHAR && dt != TENZZA_DTYPE_I128;
}

__device__ __forceinline__ uint64_t ReadCanonicalFixedKey64(const JoinKeyColumnDevice &kc,
                                                            uint64_t r) {
    switch (kc.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return static_cast<uint64_t>(LoadSignedI64(kc, r));
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
        return LoadUnsignedU64(kc, r);
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(kc.data)[r]));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(kc.data)[r]);
    default:
        return 0ULL;
    }
}

__device__ inline bool EvalZeroMatTinyExpr64(const tenzza::expr::tiny::TinyAluProgV2 *tp,
                                             uint8_t tbl_idx, const int32_t *rids, uint64_t &v_out,
                                             bool &ok_out, uint32_t *d_ovf) {
    if (tp == nullptr) return false;
    const int32_t r = rids[tbl_idx];
    if (r < 0) return false;
    bool ovf = false, fb = false;
    tenzza::expr::tiny::EvalTinyAluProgV2Dev(*tp, static_cast<uint64_t>(r), nullptr, v_out, ok_out,
                                             ovf, fb);
    if (ovf && d_ovf != nullptr) RecordDevOverflow(d_ovf);
    return !fb;
}

__device__ __forceinline__ bool TryPackJoinKeyStrShort128(const JoinKeyColumnDevice &kc, int32_t r,
                                                          tenzza::fusion::ShortStrKey128 &out) {
    if (r < 0 || !KeyRowIsValid(kc, static_cast<uint64_t>(r))) {
        out = tenzza::fusion::MakeShortStrNull();
        return true;
    }
    JoinStringByteCursor cur;
    cur.Init(kc.str, static_cast<uint64_t>(r));
    uint8_t buf[16];
    uint32_t len = 0u;
    uint8_t b = 0u;
    while (cur.NextByte(b)) {
        if (len >= tenzza::fusion::kShortStrMaxBytes) return false;
        buf[len++] = b;
    }
    return tenzza::fusion::PackShortStrKey128(buf, len, true, out);
}

static __device__ __noinline__ uint64_t HashZeroMatRow(const ZeroMatAggCtxDev &c, const int32_t *rids) {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        const auto &ks = c.keys[k];
        if (ks.is_expr) {
            uint64_t v = 0ULL; tenzza::expr::ExprStrSlice sl{}; bool ok = false;
            if (!EvalZeroMatTinyExpr64(ks.tiny_expr, ks.tiny_tbl_idx, rids, v, ok, c.ovf_flag)) {
                EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, c.ovf_flag);
            }
            h = CombineHash64(h, !ok ? (0xD1B54A32D192ED03ULL ^ k)
                                     : (ks.dtype == TENZZA_DTYPE_VARCHAR ? HashStrSlice(sl)
                                                                     : SplitMix64(ScalarToOrderKey(ks.dtype, v))));
        } else {
            const auto &kc = c.raw_kcols[k];
            const int32_t r = rids[c.raw_ktbl[k]];
            if (r < 0) {
                h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ k);
            } else if (kc.dtype == TENZZA_DTYPE_VARCHAR &&
                       IsSelfValidatingJoinString(kc.str.encoding_kind)) {
                const uint8_t *ptr = nullptr; uint32_t len = 0u;
                const uint64_t *sym = nullptr; const uint8_t *slen = nullptr;
                bool is_fsst = false, is_null = false;
                ResolveJoinStringSpan(kc.str, static_cast<uint64_t>(r), ptr, len, sym, slen, is_fsst, is_null);
                if (is_null) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ k);
                } else {
                    uint32_t dlen = 0u; uint64_t pref = 0ULL;
                    h = CombineHash64(h, HashAndPrefixStringSpan(ptr, len, sym, slen, is_fsst, dlen, pref));
                }
            } else {
                const bool ok = KeyRowIsValid(kc, static_cast<uint64_t>(r));
                h = CombineHash64(h, !ok ? (0xD1B54A32D192ED03ULL ^ k) : HashSingleKeyValue(kc, static_cast<uint64_t>(r)));
            }
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

static __device__ __noinline__ bool ZeroMatRowsEq(const ZeroMatAggCtxDev &c, const int32_t *ra, const int32_t *rb) {
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        const auto &ks = c.keys[k];
        if (ks.is_expr) {
            uint64_t va = 0ULL, vb = 0ULL; tenzza::expr::ExprStrSlice sa{}, sb{}; bool oka = false, okb = false;
            if (!EvalZeroMatTinyExpr64(ks.tiny_expr, ks.tiny_tbl_idx, ra, va, oka, nullptr)) {
                EvalExprBundle(*ks.expr, c.cols, ra, va, sa, oka, nullptr);
            }
            if (!EvalZeroMatTinyExpr64(ks.tiny_expr, ks.tiny_tbl_idx, rb, vb, okb, nullptr)) {
                EvalExprBundle(*ks.expr, c.cols, rb, vb, sb, okb, nullptr);
            }
            if (oka != okb) return false;
            if (!oka) continue;
            if (ks.dtype == TENZZA_DTYPE_VARCHAR ? !tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL, sa, sb)
                                             : !tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, ks.dtype, va, vb)) return false;
        } else {
            const auto &kc = c.raw_kcols[k];
            const int32_t ia = ra[c.raw_ktbl[k]], ib = rb[c.raw_ktbl[k]];
            if (ia < 0 || ib < 0) {
                if (ia < 0 && ib < 0) continue;
                const int32_t valid_r = (ia >= 0) ? ia : ib;
                if (KeyRowIsValid(kc, static_cast<uint64_t>(valid_r))) return false;
                continue;
            }
            if (kc.dtype == TENZZA_DTYPE_VARCHAR &&
                IsSelfValidatingJoinString(kc.str.encoding_kind)) {
                const uint8_t *pa = nullptr, *pb = nullptr;
                uint32_t la = 0u, lb = 0u;
                const uint64_t *syma = nullptr, *symb = nullptr;
                const uint8_t *sla = nullptr, *slb = nullptr;
                bool fa = false, fb = false, na = false, nb = false;
                ResolveJoinStringSpan(kc.str, static_cast<uint64_t>(ia), pa, la, syma, sla, fa, na);
                ResolveJoinStringSpan(kc.str, static_cast<uint64_t>(ib), pb, lb, symb, slb, fb, nb);
                if (na != nb) return false;
                if (na) continue;
                if (!StringSpansEqualExact(pa, la, syma, sla, fa, pb, lb, symb, slb, fb)) return false;
            } else {
                const bool oka = KeyRowIsValid(kc, static_cast<uint64_t>(ia));
                const bool okb = KeyRowIsValid(kc, static_cast<uint64_t>(ib));
                if (oka != okb) return false;
                if (!oka) continue;
                if (kc.dtype == TENZZA_DTYPE_VARCHAR
                        ? !StringsEqualExact(kc.str, static_cast<uint64_t>(ia), kc.str, static_cast<uint64_t>(ib))
                        : !FixedKeyValuesEqual(kc, static_cast<uint64_t>(ia), kc, static_cast<uint64_t>(ib))) return false;
            }
        }
    }
    return true;
}

__device__ __forceinline__ void LoadFastZeroMatAggValue(
    const ZeroMatAggSpecDev &as, const MultiTableColDev &mc,
    const int32_t *rids, uint64_t &sv, bool &ok) {
    sv = 0ULL;
    ok = false;
    if (as.fast_expr_kind == kZmFastExprConst) {
        sv = as.fast_const_val;
        ok = (as.fast_const_valid != 0u);
        return;
    }
    const int32_t r = rids[mc.table_idx];
    if (as.fast_expr_kind == kZmFastExprCaseNullConst) {
        const bool col_valid = (r >= 0) && tenzza::expr::ColRowValid(mc.col, static_cast<uint64_t>(r));
        const bool cond = (as.fast_negate_null != 0u) ? col_valid : !col_valid;
        sv = cond ? as.fast_const_val : as.fast_const2_val;
        ok = cond ? (as.fast_const_valid != 0u) : (as.fast_const2_valid != 0u);
        return;
    }
    if (r >= 0) {
        const uint64_t ur = static_cast<uint64_t>(r);
        if (as.agg_op == TENZZA_AGG_OP_COUNT &&
            (as.fast_expr_kind == kZmFastExprNone || as.fast_expr_kind == kZmFastExprWidenCastCol)) {
            ok = tenzza::expr::ColRowValid(mc.col, ur);
            return;
        }
        tenzza::expr::LoadScalar64FromCol(mc.col, ur, sv, ok);
    }
    if (as.fast_expr_kind == kZmFastExprCoalesceColConst && !ok) {
        sv = as.fast_const_val;
        ok = (as.fast_const_valid != 0u);
    }
}

__device__ __forceinline__ void AccumZeroMatFastOne(const ZeroMatAggSpecDev &as,
                                                    const MultiTableColDev &mc,
                                                    const int32_t *rids,
                                                    ZeroMatAggSlot &acc) {
    if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
        ++acc.count;
        return;
    }
    uint64_t sv = 0ULL;
    bool ok = false;
    LoadFastZeroMatAggValue(as, mc, rids, sv, ok);
    if (!ok) return;
    ++acc.count;
    if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
        const int64_t ahi =
            (tenzza::expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL;
        const uint64_t nlo = acc.val_lo + sv;
        acc.val_hi += ahi + ((nlo < acc.val_lo) ? 1LL : 0LL);
        acc.val_lo = nlo;
    } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
        const double cur = tenzza::runtime::semantics::BitsToDouble(acc.val_lo);
        const double add = tenzza::expr::Scalar64ToDouble(as.in_dt, sv);
        acc.val_lo = tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::semantics::CanonicalizeF64(cur + add));
    } else if (as.agg_op == TENZZA_AGG_OP_MIN || as.agg_op == TENZZA_AGG_OP_MAX) {
        uint64_t dst_tag = static_cast<uint64_t>(acc.val_hi);
        ZmCombineMinMaxLocal(as.agg_op == TENZZA_AGG_OP_MIN, as.in_dt, acc.val_lo, dst_tag,
                             ScalarToMinMaxOrderKey(as.in_dt, sv),
                             ZmMakeZeroTag(as.in_dt, sv, rids, 2u));
        acc.val_hi = static_cast<int64_t>(dst_tag);
    }
}

__device__ inline void LoadZeroMatAggValue(const ZeroMatAggCtxDev &c, const ZeroMatAggSpecDev &as,
                                           const int32_t *rids, uint64_t &sv, TenzzaI128 &v128,
                                           bool &ok) {
    sv = 0ULL;
    v128 = {0ULL, 0LL};
    ok = false;
    if (as.has_expr && (as.expr || as.tiny_expr)) {
        if (as.fast_expr_kind == kZmFastExprConst) {
            sv = as.fast_const_val;
            ok = (as.fast_const_valid != 0u);
        } else if (as.fast_expr_kind != kZmFastExprNone) {
            LoadFastZeroMatAggValue(as, c.cols[as.col_idx], rids, sv, ok);
        } else if (EvalZeroMatTinyExpr64(as.tiny_expr, as.tiny_tbl_idx, rids, sv, ok, c.ovf_flag)) {
            return;
        } else if (as.expr != nullptr) {
            tenzza::expr::ExprStrSlice sl{};
            EvalExprBundle(*as.expr, c.cols, rids, sv, sl, ok, c.ovf_flag);
        } else {
            const auto &mc = c.cols[as.col_idx];
            const int32_t r = rids[mc.table_idx];
            if (r >= 0) {
                const uint64_t ur = static_cast<uint64_t>(r);
                ok = tenzza::expr::ColRowValid(mc.col, ur);
                if (ok && mc.col.dtype == TENZZA_DTYPE_I128) v128 = static_cast<const TenzzaI128 *>(mc.col.data)[ur];
                else if (ok && mc.col.dtype != TENZZA_DTYPE_VARCHAR) tenzza::expr::LoadScalar64FromCol(mc.col, ur, sv, ok);
            }
        }
    } else {
        const auto &mc = c.cols[as.col_idx];
        const int32_t r = rids[mc.table_idx];
        if (r >= 0) {
            const uint64_t ur = static_cast<uint64_t>(r);
            ok = tenzza::expr::ColRowValid(mc.col, ur);
            if (ok && mc.col.dtype == TENZZA_DTYPE_I128) v128 = static_cast<const TenzzaI128 *>(mc.col.data)[ur];
            else if (ok && mc.col.dtype != TENZZA_DTYPE_VARCHAR) tenzza::expr::LoadScalar64FromCol(mc.col, ur, sv, ok);
        }
    }
}

__device__ inline void AccumulateZeroMatRowToSlot(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                                  ZeroMatAggSlot *ga) {
    const int32_t prow = rids[c.num_tables - 1u];
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const auto &as = c.aggs[a];
        if (as.has_fmask && as.fmask && prow >= 0 && !RowIsValid(as.fmask, static_cast<uint64_t>(prow))) continue;
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) { atomicAdd(reinterpret_cast<U64 *>(&ga[a].count), 1ULL); continue; }
        uint64_t sv = 0ULL; TenzzaI128 v128{0ULL, 0LL}; bool ok = false;
        LoadZeroMatAggValue(c, as, rids, sv, v128, ok);
        if (!ok) continue;
        atomicAdd(reinterpret_cast<U64 *>(&ga[a].count), 1ULL);
        if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (as.in_dt == TENZZA_DTYPE_I128) AtomicAddSignedI128(&ga[a].val_lo, &ga[a].val_hi, v128.lo, v128.hi);
            else AtomicAddSignedI128(&ga[a].val_lo, &ga[a].val_hi, sv,
                                     (tenzza::expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL);
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            AtomicAddF64(&ga[a].val_lo, tenzza::expr::Scalar64ToDouble(as.in_dt, sv));
        } else if (as.agg_op == TENZZA_AGG_OP_MIN || as.agg_op == TENZZA_AGG_OP_MAX) {
            ZmAtomicMergeMinMax(as.agg_op == TENZZA_AGG_OP_MIN, as.in_dt, &ga[a].val_lo,
                                &ga[a].val_hi, ScalarToMinMaxOrderKey(as.in_dt, sv),
                                ZmMakeZeroTag(as.in_dt, sv, rids, c.num_tables));
        }
    }
}

__device__ inline void AccumulateZeroMatRowLocal(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                                 ZeroMatAggSlot *reg_acc) {
    const int32_t prow = rids[c.num_tables - 1u];
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const auto &as = c.aggs[a];
        if (as.has_fmask && as.fmask && prow >= 0 && !RowIsValid(as.fmask, static_cast<uint64_t>(prow))) continue;
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) { ++reg_acc[a].count; continue; }
        uint64_t sv = 0ULL; TenzzaI128 v128{0ULL, 0LL}; bool ok = false;
        LoadZeroMatAggValue(c, as, rids, sv, v128, ok);
        if (!ok) continue;
        ++reg_acc[a].count;
        if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            const uint64_t alo = (as.in_dt == TENZZA_DTYPE_I128) ? v128.lo : sv;
            const int64_t ahi = (as.in_dt == TENZZA_DTYPE_I128)
                                    ? v128.hi
                                    : ((tenzza::expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL);
            const uint64_t nlo = reg_acc[a].val_lo + alo;
            reg_acc[a].val_hi += ahi + ((nlo < reg_acc[a].val_lo) ? 1LL : 0LL);
            reg_acc[a].val_lo = nlo;
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            const double cur = tenzza::runtime::semantics::BitsToDouble(reg_acc[a].val_lo);
            const double add = tenzza::expr::Scalar64ToDouble(as.in_dt, sv);
            reg_acc[a].val_lo = tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::semantics::CanonicalizeF64(cur + add));
        } else if (as.agg_op == TENZZA_AGG_OP_MIN || as.agg_op == TENZZA_AGG_OP_MAX) {
            uint64_t dst_tag = static_cast<uint64_t>(reg_acc[a].val_hi);
            ZmCombineMinMaxLocal(as.agg_op == TENZZA_AGG_OP_MIN, as.in_dt, reg_acc[a].val_lo,
                                 dst_tag, ScalarToMinMaxOrderKey(as.in_dt, sv),
                                 ZmMakeZeroTag(as.in_dt, sv, rids, c.num_tables));
            reg_acc[a].val_hi = static_cast<int64_t>(dst_tag);
        }
    }
}

__device__ inline void MergeOneZeroMatSlotToGlobal(const ZeroMatAggSpecDev &as,
                                                   const ZeroMatAggSlot &s, ZeroMatAggSlot &g) {
    if (s.count == 0ULL) return;
    atomicAdd(reinterpret_cast<U64 *>(&g.count), static_cast<U64>(s.count));
    if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
        AtomicAddSignedI128(&g.val_lo, &g.val_hi, s.val_lo, s.val_hi);
    } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
        AtomicAddF64(&g.val_lo, tenzza::runtime::semantics::BitsToDouble(s.val_lo));
    } else if (as.agg_op == TENZZA_AGG_OP_MIN || as.agg_op == TENZZA_AGG_OP_MAX) {
        ZmAtomicMergeMinMax(as.agg_op == TENZZA_AGG_OP_MIN, as.in_dt, &g.val_lo, &g.val_hi,
                            s.val_lo, static_cast<uint64_t>(s.val_hi));
    }
}

// Portable block-level pre-aggregation state (register-local for ungrouped <= 8 aggs,
// shared-memory ungrouped for > 8 aggs, or lock-free direct-mapped SMEM group cache
// for grouped queries). Uses only __syncthreads(), 100% wave32/wave64 portable.
struct ZeroMatBlockPreAgg {
    uint32_t mode;
    uint32_t cache_slots;
    uint32_t last_gid;
    uint8_t has_last_gid;
    uint8_t has_last_key0;
    uint8_t last_key0_null;
    uint8_t can_reg_grp;
    uint64_t last_raw_key0;
    uint32_t *s_tags;
    ZeroMatAggSlot *s_slots;
    uint64_t *s_red_lo;
    int64_t *s_red_hi;
    ZeroMatAggSlot reg_acc[kZeroMatMaxRegAggs];

    __device__ inline void ResetRegAcc(const ZeroMatAggCtxDev &c) {
        for (uint32_t a = 0u; a < c.num_aggs; ++a) {
            reg_acc[a] = {(c.aggs[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
        }
    }

    __device__ __noinline__ void FlushHotGroup(const ZeroMatAggCtxDev &c) {
        if (!has_last_gid) return;
        const uint32_t gid = last_gid;
        has_last_gid = 0u;
        has_last_key0 = 0u;
        if (gid >= c.group_cap) return;
        ZeroMatAggSlot *dst = nullptr;
        if (mode == 3u) {
            const uint32_t slot = gid & (cache_slots - 1u);
            uint32_t cur = static_cast<const volatile uint32_t *>(s_tags)[slot];
            if (cur == 0xFFFFFFFFu) {
                const uint32_t old = atomicCAS(&s_tags[slot], 0xFFFFFFFFu, gid);
                cur = (old == 0xFFFFFFFFu) ? gid : old;
            }
            if (cur == gid) {
                dst = s_slots + static_cast<size_t>(slot) * c.num_aggs;
            }
        }
        if (dst == nullptr) {
            dst = c.states + static_cast<size_t>(gid) * c.num_aggs;
        }
        for (uint32_t a = 0u; a < c.num_aggs; ++a) {
            MergeOneZeroMatSlotToGlobal(c.aggs[a], reg_acc[a], dst[a]);
        }
    }

    __device__ inline void Init(const ZeroMatAggCtxDev &c, uint8_t *smem_raw, uint32_t smem_bytes) {
        mode = 0u;
        cache_slots = 0u;
        last_gid = 0u;
        has_last_gid = 0u;
        has_last_key0 = 0u;
        last_key0_null = 0u;
        can_reg_grp = (c.num_keys > 0u && c.num_aggs <= kZeroMatMaxRegAggs) ? 1u : 0u;
        last_raw_key0 = 0ULL;
        s_tags = nullptr;
        s_slots = nullptr;
        s_red_lo = nullptr;
        s_red_hi = nullptr;
        const uint32_t tid = threadIdx.x;
        if (c.num_keys == 0u) {
            if (c.num_aggs <= kZeroMatMaxRegAggs && smem_bytes >= (kBlockThreads * 16u)) {
                mode = 1u;
                s_red_lo = reinterpret_cast<uint64_t *>(smem_raw);
                s_red_hi = reinterpret_cast<int64_t *>(smem_raw + kBlockThreads * sizeof(uint64_t));
                for (uint32_t a = 0u; a < c.num_aggs; ++a) {
                    reg_acc[a] = {(c.aggs[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
                }
            } else if (smem_bytes >= c.num_aggs * sizeof(ZeroMatAggSlot)) {
                mode = 2u;
                s_slots = reinterpret_cast<ZeroMatAggSlot *>(smem_raw);
                if (tid < c.num_aggs) {
                    s_slots[tid] = {(c.aggs[tid].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
                }
                __syncthreads();
            }
            return;
        }
        // Grouped: pick largest power-of-2 cache_slots in [4, 128] fitting smem_bytes.
        uint32_t best = 0u;
        const uint32_t na = c.num_aggs;
        for (uint32_t s = 128u; s >= 4u; s >>= 1u) {
            const uint32_t tag_bytes = (s * sizeof(uint32_t) + 15u) & ~15u;
            const uint32_t agg_bytes = s * na * static_cast<uint32_t>(sizeof(ZeroMatAggSlot));
            if (tag_bytes + agg_bytes <= smem_bytes) {
                best = s;
                break;
            }
        }
        if (best >= 4u) {
            mode = 3u;
            cache_slots = best;
            const uint32_t tag_bytes = (best * sizeof(uint32_t) + 15u) & ~15u;
            s_tags = reinterpret_cast<uint32_t *>(smem_raw);
            s_slots = reinterpret_cast<ZeroMatAggSlot *>(smem_raw + tag_bytes);
            for (uint32_t i = tid; i < best; i += kBlockThreads) s_tags[i] = 0xFFFFFFFFu;
            const uint32_t tot_slots = best * na;
            for (uint32_t i = tid; i < tot_slots; i += kBlockThreads) {
                s_slots[i] = {(c.aggs[i % na].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
            }
            __syncthreads();
        }
    }

    __device__ inline void Flush(const ZeroMatAggCtxDev &c) {
        const uint32_t tid = threadIdx.x;
        if (mode == 1u) {
            for (uint32_t a = 0u; a < c.num_aggs; ++a) {
                const auto &as = c.aggs[a];
                s_red_lo[tid] = reg_acc[a].count;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st) s_red_lo[tid] += s_red_lo[tid + st];
                    __syncthreads();
                }
                const uint64_t tot_cnt = s_red_lo[0];
                __syncthreads();
                if (tot_cnt == 0ULL) continue;
                if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.agg_op == TENZZA_AGG_OP_COUNT) {
                    if (tid == 0u) atomicAdd(reinterpret_cast<U64 *>(&c.states[a].count), static_cast<U64>(tot_cnt));
                    continue;
                }
                if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
                    s_red_lo[tid] = reg_acc[a].val_lo;
                    s_red_hi[tid] = reg_acc[a].val_hi;
                    __syncthreads();
                    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                        if (tid < st) {
                            const uint64_t nlo = s_red_lo[tid] + s_red_lo[tid + st];
                            s_red_hi[tid] += s_red_hi[tid + st] + ((nlo < s_red_lo[tid]) ? 1LL : 0LL);
                            s_red_lo[tid] = nlo;
                        }
                        __syncthreads();
                    }
                    if (tid == 0u) {
                        ZeroMatAggSlot merged{s_red_lo[0], s_red_hi[0], tot_cnt};
                        MergeOneZeroMatSlotToGlobal(as, merged, c.states[a]);
                    }
                    __syncthreads();
                } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
                    s_red_lo[tid] = reg_acc[a].val_lo;
                    s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
                    __syncthreads();
                    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                        if (tid < st && s_red_hi[tid + st] != 0LL) {
                            if (s_red_hi[tid] == 0LL) {
                                s_red_lo[tid] = s_red_lo[tid + st];
                                s_red_hi[tid] = 1LL;
                            } else {
                                const double d = tenzza::runtime::semantics::CanonicalizeF64(
                                    tenzza::runtime::semantics::BitsToDouble(s_red_lo[tid]) +
                                    tenzza::runtime::semantics::BitsToDouble(s_red_lo[tid + st]));
                                s_red_lo[tid] = tenzza::runtime::semantics::DoubleToBits(d);
                            }
                        }
                        __syncthreads();
                    }
                    if (tid == 0u && s_red_hi[0] != 0LL) {
                        ZeroMatAggSlot merged{s_red_lo[0], 0LL, tot_cnt};
                        MergeOneZeroMatSlotToGlobal(as, merged, c.states[a]);
                    }
                    __syncthreads();
                } else {
                    const bool is_min = (as.agg_op == TENZZA_AGG_OP_MIN);
                    s_red_lo[tid] = reg_acc[a].val_lo;
                    s_red_hi[tid] = (reg_acc[a].count > 0ULL)
                                        ? ((reg_acc[a].val_hi != 0LL) ? reg_acc[a].val_hi : 1LL)
                                        : 0LL;
                    __syncthreads();
                    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                        if (tid < st && s_red_hi[tid + st] != 0LL) {
                            const uint64_t oth_raw = static_cast<uint64_t>(s_red_hi[tid + st]);
                            const uint64_t oth_tag = (oth_raw >= 2ULL) ? oth_raw : 0ULL;
                            if (s_red_hi[tid] == 0LL) {
                                s_red_lo[tid] = s_red_lo[tid + st];
                                s_red_hi[tid] = s_red_hi[tid + st];
                            } else {
                                const uint64_t cur_raw = static_cast<uint64_t>(s_red_hi[tid]);
                                uint64_t cur_tag = (cur_raw >= 2ULL) ? cur_raw : 0ULL;
                                ZmCombineMinMaxLocal(is_min, as.in_dt, s_red_lo[tid], cur_tag,
                                                     s_red_lo[tid + st], oth_tag);
                                s_red_hi[tid] = static_cast<int64_t>((cur_tag >= 2ULL) ? cur_tag : 1ULL);
                            }
                        }
                        __syncthreads();
                    }
                    if (tid == 0u && s_red_hi[0] != 0LL) {
                        const uint64_t fraw = static_cast<uint64_t>(s_red_hi[0]);
                        ZeroMatAggSlot merged{s_red_lo[0],
                                              (fraw >= 2ULL) ? static_cast<int64_t>(fraw) : 0LL,
                                              tot_cnt};
                        MergeOneZeroMatSlotToGlobal(as, merged, c.states[a]);
                    }
                    __syncthreads();
                }
            }
        } else if (mode == 2u) {
            __syncthreads();
            if (tid < c.num_aggs) {
                MergeOneZeroMatSlotToGlobal(c.aggs[tid], s_slots[tid], c.states[tid]);
            }
        } else {
            if (can_reg_grp != 0u) {
                FlushHotGroup(c);
            }
            if (mode == 3u) {
                __syncthreads();
                const uint32_t na = c.num_aggs;
                const uint32_t tot = cache_slots * na;
                for (uint32_t idx = tid; idx < tot; idx += kBlockThreads) {
                    const uint32_t slot = idx / na;
                    const uint32_t gid = s_tags[slot];
                    if (gid != 0xFFFFFFFFu && gid < c.group_cap) {
                        const uint32_t a = idx - slot * na;
                        MergeOneZeroMatSlotToGlobal(c.aggs[a], s_slots[idx],
                                                    c.states[static_cast<size_t>(gid) * na + a]);
                    }
                }
            }
        }
    }
};

__device__ __forceinline__ bool LookupOrInsertZeroMatInlineKey0(
    const ZeroMatAggCtxDev &c, uint64_t k0_raw, bool k0_is_null,
    const int32_t *rids, uint32_t &gid_out) {
    uint64_t h = CombineHash64(0x517CC1B727220A95ULL,
                               k0_is_null ? 0xD1B54A32D192ED03ULL : SplitMix64(k0_raw));
    if (h == 0ULL) h = 1ULL;
    const uint8_t knull = k0_is_null ? 1u : 0u;
    uint64_t pos = h & c.ht_mask;
    uint64_t probes = 0ULL;
    while (probes <= c.ht_mask) {
        const uint32_t st = AtomicLoadAcqU32(&c.gslots[pos].state);
        if (st == 0u) {
            if (AtomicCasAcqRelU32(&c.gslots[pos].state, 0u, 1u)) {
                const uint32_t ng = atomicAdd(c.num_groups, 1u);
                c.gslots[pos].hash64 = h;
                c.gslots[pos].inline_key0 = k0_raw;
                c.gslots[pos].inline_key0_null = knull;
                c.gslots[pos].group_id = ng;
                for (uint32_t t = 0u; t < c.num_tables; ++t) c.gslots[pos].rep_rows[t] = rids[t];
                if (ng < c.group_cap) {
                    int32_t *dst = c.greps + static_cast<size_t>(ng) * kMaxTablesInChain;
                    for (uint32_t t = 0u; t < c.num_tables; ++t) dst[t] = rids[t];
                } else {
                    atomicOr(c.cap_err, 1u);
                }
                (void)AtomicCasAcqRelU32(&c.gslots[pos].state, 1u, 2u);
                gid_out = ng;
                return ng < c.group_cap;
            }
            continue;
        }
        if (st == 1u) continue;
        if (c.gslots[pos].hash64 == h &&
            c.gslots[pos].inline_key0_null == knull &&
            (k0_is_null || c.gslots[pos].inline_key0 == k0_raw)) {
            gid_out = c.gslots[pos].group_id;
            return gid_out < c.group_cap;
        }
        pos = (pos + 1ULL) & c.ht_mask;
        ++probes;
    }
    atomicOr(c.cap_err, 1u);
    return false;
}

static __device__ __noinline__ bool LookupOrInsertZeroMatGeneral(
    const ZeroMatAggCtxDev &c, const int32_t *rids, uint32_t &gid_out) {
    uint32_t gid = 0u;
    bool found = false;
    if (c.use_short_str_key0 != 0u && c.gslot_key1 != nullptr) {
        tenzza::fusion::ShortStrKey128 sk{};
        const bool is_short = TryPackJoinKeyStrShort128(c.raw_kcols[0], rids[c.raw_ktbl[0]], sk);
        uint64_t h = is_short ? tenzza::fusion::ShortStrKey128Hash(sk) : HashZeroMatRow(c, rids);
        if (h == 0ULL) h = 1ULL;
        const uint8_t tag = is_short ? 1u : 2u;
        uint64_t pos = h & c.ht_mask, probes = 0ULL;
        // Wave32/Wave64 SIMT-progress-safe protocol: no `continue` or `break` skips the CAS
        // winner's state=2 publish within the same loop iteration, preventing intra-wave deadlock.
        while (!found && probes <= c.ht_mask) {
            uint32_t st = c.gslots[pos].state;
            if (st != 2u) st = AtomicLoadAcqU32(&c.gslots[pos].state);
            if (st == 0u && AtomicCasAcqRelU32(&c.gslots[pos].state, 0u, 1u)) {
                const uint32_t ng = atomicAdd(c.num_groups, 1u);
                c.gslots[pos].hash64 = h;
                c.gslots[pos].inline_key0 = is_short ? sk.hi : 0ULL;
                c.gslot_key1[pos] = is_short ? sk.lo : 0ULL;
                c.gslots[pos].inline_key0_null = tag;
                c.gslots[pos].group_id = ng;
                for (uint32_t t = 0u; t < c.num_tables; ++t) c.gslots[pos].rep_rows[t] = rids[t];
                if (ng < c.group_cap) {
                    int32_t *dst = c.greps + static_cast<size_t>(ng) * kMaxTablesInChain;
                    for (uint32_t t = 0u; t < c.num_tables; ++t) dst[t] = rids[t];
                } else { atomicOr(c.cap_err, 1u); }
                (void)AtomicCasAcqRelU32(&c.gslots[pos].state, 1u, 2u);
                gid = ng; found = true;
            } else if (st == 2u) {
                if (c.gslots[pos].hash64 == h && c.gslots[pos].inline_key0_null == tag) {
                    const bool match = is_short
                        ? (c.gslots[pos].inline_key0 == sk.hi && c.gslot_key1[pos] == sk.lo)
                        : ZeroMatRowsEq(c, rids, c.gslots[pos].rep_rows);
                    if (match) { gid = c.gslots[pos].group_id; found = true; }
                }
                if (!found) { pos = (pos + 1ULL) & c.ht_mask; ++probes; }
            }
        }
    } else {
        const uint64_t h = HashZeroMatRow(c, rids);
        uint64_t pos = h & c.ht_mask, probes = 0ULL;
        while (!found && probes <= c.ht_mask) {
            uint32_t st = c.gslots[pos].state;
            if (st != 2u) {
                st = AtomicLoadAcqU32(&c.gslots[pos].state);
            }
            if (st == 0u) {
                if (AtomicCasAcqRelU32(&c.gslots[pos].state, 0u, 1u)) {
                    const uint32_t ng = atomicAdd(c.num_groups, 1u);
                    c.gslots[pos].hash64 = h;
                    c.gslots[pos].inline_key0 = 0ULL;
                    c.gslots[pos].inline_key0_null = 0u;
                    c.gslots[pos].group_id = ng;
                    for (uint32_t t = 0u; t < c.num_tables; ++t) c.gslots[pos].rep_rows[t] = rids[t];
                    if (ng < c.group_cap) {
                        int32_t *dst = c.greps + static_cast<size_t>(ng) * kMaxTablesInChain;
                        for (uint32_t t = 0u; t < c.num_tables; ++t) dst[t] = rids[t];
                    } else { atomicOr(c.cap_err, 1u); }
                    (void)AtomicCasAcqRelU32(&c.gslots[pos].state, 1u, 2u);
                    gid = ng; found = true; break;
                }
                continue;
            }
            if (st == 1u) continue;
            if (c.gslots[pos].hash64 == h && ZeroMatRowsEq(c, rids, c.gslots[pos].rep_rows)) {
                gid = c.gslots[pos].group_id; found = true; break;
            }
            pos = (pos + 1ULL) & c.ht_mask; ++probes;
        }
    }
    gid_out = gid;
    return found;
}

__device__ inline void AccumulateZeroMatRow(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                            ZeroMatBlockPreAgg *pre = nullptr) {
    const int32_t prow = rids[c.num_tables - 1u];
    if (c.global_fmask && prow >= 0 && !RowIsValid(c.global_fmask, static_cast<uint64_t>(prow))) return;
    if (c.num_keys == 0u) {
        if (pre != nullptr) {
            if (pre->mode == 1u) { AccumulateZeroMatRowLocal(c, rids, pre->reg_acc); return; }
            if (pre->mode == 2u) { AccumulateZeroMatRowToSlot(c, rids, pre->s_slots); return; }
        }
        AccumulateZeroMatRowToSlot(c, rids, c.states);
        return;
    }
    const bool inline_k0 = IsZeroMatInlineFixedKey(c);
    bool k0_is_null = false;
    uint64_t k0_raw = 0ULL;
    uint32_t gid = 0u;
    bool found = false;
    if (inline_k0) {
        if (c.keys[0].is_expr != 0u) {
            uint64_t v = 0ULL;
            tenzza::expr::ExprStrSlice sl{};
            bool ok = false;
            if (!EvalZeroMatTinyExpr64(c.keys[0].tiny_expr, c.keys[0].tiny_tbl_idx, rids, v, ok, c.ovf_flag)) {
                EvalExprBundle(*c.keys[0].expr, c.cols, rids, v, sl, ok, c.ovf_flag);
            }
            if (!ok) {
                k0_is_null = true;
            } else {
                k0_raw = ScalarToOrderKey(c.keys[0].dtype, v);
            }
        } else {
            const auto &kc = c.raw_kcols[0];
            const int32_t r0 = rids[c.raw_ktbl[0]];
            if (r0 < 0 || !KeyRowIsValid(kc, static_cast<uint64_t>(r0))) {
                k0_is_null = true;
            } else {
                k0_raw = ReadCanonicalFixedKey64(kc, static_cast<uint64_t>(r0));
            }
        }
        if (pre != nullptr && pre->can_reg_grp != 0u && pre->has_last_key0 != 0u &&
            pre->last_key0_null == (k0_is_null ? 1u : 0u) &&
            (k0_is_null || pre->last_raw_key0 == k0_raw)) {
            AccumulateZeroMatRowLocal(c, rids, pre->reg_acc);
            return;
        }
        found = LookupOrInsertZeroMatInlineKey0(c, k0_raw, k0_is_null, rids, gid);
    } else {
        found = LookupOrInsertZeroMatGeneral(c, rids, gid);
    }
    if (!found || gid >= c.group_cap) { atomicOr(c.cap_err, 1u); return; }

    if (pre != nullptr && pre->can_reg_grp != 0u) {
        if (pre->has_last_gid == 0u || pre->last_gid != gid) {
            pre->FlushHotGroup(c);
            pre->ResetRegAcc(c);
            pre->has_last_gid = 1u;
            pre->last_gid = gid;
        }
        if (inline_k0) {
            pre->has_last_key0 = 1u;
            pre->last_key0_null = k0_is_null ? 1u : 0u;
            pre->last_raw_key0 = k0_raw;
        }
        AccumulateZeroMatRowLocal(c, rids, pre->reg_acc);
        return;
    }

    if (pre != nullptr && pre->mode == 3u) {
        const uint32_t slot = gid & (pre->cache_slots - 1u);
        uint32_t cur = static_cast<const volatile uint32_t *>(pre->s_tags)[slot];
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&pre->s_tags[slot], 0xFFFFFFFFu, gid);
            cur = (old == 0xFFFFFFFFu) ? gid : old;
        }
        if (cur == gid) {
            AccumulateZeroMatRowToSlot(c, rids, pre->s_slots + static_cast<size_t>(slot) * c.num_aggs);
            return;
        }
    }
    AccumulateZeroMatRowToSlot(c, rids, c.states + static_cast<size_t>(gid) * c.num_aggs);
}

// Portable wave32/wave64 cooperative primitives for skewed 1:N chain expansion (0 extra SMEM).
inline constexpr uint32_t kZeroMatCoopChainThresh = 8u;

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
using ZeroMatWaveMask = uint64_t;
#else
using ZeroMatWaveMask = uint32_t;
#endif

__device__ __forceinline__ uint32_t ZeroMatWaveSize() {
    return static_cast<uint32_t>(warpSize);
}

__device__ __forceinline__ uint32_t ZeroMatLaneId() {
    return static_cast<uint32_t>(threadIdx.x) & (static_cast<uint32_t>(warpSize) - 1u);
}

__device__ __forceinline__ ZeroMatWaveMask ZeroMatWaveBallot(bool pred) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint64_t>(__ballot(pred ? 1 : 0));
#else
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, pred ? 1 : 0));
#endif
}

__device__ __forceinline__ uint32_t ZeroMatWaveShflU32(uint32_t val, int src_lane) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__shfl(static_cast<int>(val), src_lane));
#else
    return static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, val, src_lane));
#endif
}

__device__ __forceinline__ uint64_t ZeroMatWaveShflU64(uint64_t val, int src_lane) {
    const uint32_t lo = ZeroMatWaveShflU32(static_cast<uint32_t>(val), src_lane);
    const uint32_t hi = ZeroMatWaveShflU32(static_cast<uint32_t>(val >> 32u), src_lane);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

__device__ __forceinline__ uint32_t ZeroMatCtzMask(ZeroMatWaveMask mask) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
#else
    return static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
#endif
}

struct PreparedZeroMatHost {
    bool enabled = false;
    bool use_short_str_key0 = false;
    uint32_t num_tables = 2u, nk = 0u, na = 0u;
    uint64_t gcap = 1ULL, ht_cap = 1ULL;
    std::vector<ZeroMatKeySpecDev> keys;
    std::vector<JoinKeyColumnDevice> rkcols;
    std::vector<uint8_t> rktbl;
    std::vector<InlineExprBundle> kexprs, aexprs;
    std::vector<int32_t> kexpr_idx, aexpr_idx;
    std::vector<tenzza::expr::tiny::TinyAluProgV2> tiny_kexprs, tiny_aexprs;
    std::vector<int32_t> k_tiny_idx, a_tiny_idx;
    std::vector<ZeroMatAggSpecDev> aggs;
    const uint64_t *gfmask = nullptr;
};

