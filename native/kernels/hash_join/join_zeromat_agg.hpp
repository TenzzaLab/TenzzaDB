// SPDX-License-Identifier: Apache-2.0
// Zero-materialization Probe -> Expr -> Agg sink (ungrouped & grouped) with
// portable block-level register + shared-memory pre-aggregation (__syncthreads(),
// wave32/wave64 safe). Included inside namespace tqex_hash_join_core.
#pragma once

struct ZeroMatAggSlot { uint64_t val_lo; int64_t val_hi; uint64_t count; };
struct alignas(64) ZeroMatGroupSlot {
    uint64_t hash64;
    uint64_t inline_key0;
    uint32_t state, group_id;
    int32_t rep_rows[kMaxTablesInChain];
    uint8_t inline_key0_null, _pad[3];
};
static_assert(sizeof(ZeroMatGroupSlot) == 64u, "ZeroMatGroupSlot must remain 64 bytes");
struct ZeroMatKeySpecDev { uint32_t col_idx; uint8_t is_expr, dtype, _pad[2]; const InlineExprBundle *expr; };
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
};

constexpr uint32_t kZeroMatMaxRegAggs = 8u;

__device__ inline uint64_t ScalarToOrderKey(uint8_t dt, uint64_t r) {
    if (tqex_expr::IsSignedIntDType(dt)) return r ^ 0x8000000000000000ULL;
    if (dt == TQEX_TCR_F32) return tqex_semantics::FloatTotalOrderKey(tqex_semantics::BitsToFloat(static_cast<uint32_t>(r)));
    if (dt == TQEX_TCR_F64) return tqex_semantics::DoubleTotalOrderKey(tqex_semantics::BitsToDouble(r));
    return r;
}
__device__ inline uint64_t OrderKeyToScalar(uint8_t dt, uint64_t k) {
    if (tqex_expr::IsSignedIntDType(dt)) return k ^ 0x8000000000000000ULL;
    if (dt == TQEX_TCR_F32) return tqex_semantics::FloatToBits(tqex_tcr_prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(k)));
    if (dt == TQEX_TCR_F64) return tqex_semantics::DoubleToBits(tqex_tcr_prim::CanonicalOrderKeyToDouble(k));
    return k;
}
__device__ inline uint64_t HashStrSlice(const tqex_expr::ExprStrSlice &sl) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < sl.len; ++i) { h ^= sl.ptr[i]; h *= 0x100000001B3ULL; }
    return SplitMix64(h ^ (static_cast<uint64_t>(sl.len) << 32u));
}

__device__ __forceinline__ bool IsZeroMatInlineFixedKey(const ZeroMatAggCtxDev &c) {
    if (c.num_keys != 1u) return false;
    if (c.keys[0].is_expr != 0u) {
        return c.keys[0].expr != nullptr && c.keys[0].dtype != TQEX_TCR_VARCHAR &&
               c.keys[0].dtype != TQEX_TCR_I128;
    }
    const int32_t dt = c.raw_kcols[0].dtype;
    return dt != TQEX_TCR_VARCHAR && dt != TQEX_TCR_I128;
}

__device__ __forceinline__ uint64_t ReadCanonicalFixedKey64(const JoinKeyColumnDevice &kc,
                                                            uint64_t r) {
    switch (kc.dtype) {
    case TQEX_TCR_I8:
    case TQEX_TCR_I16:
    case TQEX_TCR_I32:
    case TQEX_TCR_I64:
        return static_cast<uint64_t>(LoadSignedI64(kc, r));
    case TQEX_TCR_U8:
    case TQEX_TCR_U16:
    case TQEX_TCR_U32:
    case TQEX_TCR_U64:
    case TQEX_TCR_BOOL:
        return LoadUnsignedU64(kc, r);
    case TQEX_TCR_F32:
        return static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(kc.data)[r]));
    case TQEX_TCR_F64:
        return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(kc.data)[r]);
    default:
        return 0ULL;
    }
}

__device__ __noinline__ uint64_t HashZeroMatRow(const ZeroMatAggCtxDev &c, const int32_t *rids) {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        const auto &ks = c.keys[k];
        if (ks.is_expr) {
            uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{}; bool ok = false;
            EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, c.ovf_flag);
            h = CombineHash64(h, !ok ? (0xD1B54A32D192ED03ULL ^ k)
                                     : (ks.dtype == TQEX_TCR_VARCHAR ? HashStrSlice(sl)
                                                                     : SplitMix64(ScalarToOrderKey(ks.dtype, v))));
        } else {
            const auto &kc = c.raw_kcols[k];
            const int32_t r = rids[c.raw_ktbl[k]];
            if (r < 0) {
                h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ k);
            } else if (kc.dtype == TQEX_TCR_VARCHAR && kc.str.encoding_kind == 4u) {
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

__device__ __noinline__ bool ZeroMatRowsEq(const ZeroMatAggCtxDev &c, const int32_t *ra, const int32_t *rb) {
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        const auto &ks = c.keys[k];
        if (ks.is_expr) {
            uint64_t va = 0ULL, vb = 0ULL; tqex_expr::ExprStrSlice sa{}, sb{}; bool oka = false, okb = false;
            EvalExprBundle(*ks.expr, c.cols, ra, va, sa, oka, nullptr);
            EvalExprBundle(*ks.expr, c.cols, rb, vb, sb, okb, nullptr);
            if (oka != okb) return false;
            if (!oka) continue;
            if (ks.dtype == TQEX_TCR_VARCHAR ? !tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, sa, sb)
                                             : !tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ks.dtype, va, vb)) return false;
        } else {
            const auto &kc = c.raw_kcols[k];
            const int32_t ia = ra[c.raw_ktbl[k]], ib = rb[c.raw_ktbl[k]];
            if (ia < 0 || ib < 0) {
                if (ia < 0 && ib < 0) continue;
                const int32_t valid_r = (ia >= 0) ? ia : ib;
                if (KeyRowIsValid(kc, static_cast<uint64_t>(valid_r))) return false;
                continue;
            }
            if (kc.dtype == TQEX_TCR_VARCHAR && kc.str.encoding_kind == 4u) {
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
                if (kc.dtype == TQEX_TCR_VARCHAR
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
        const bool col_valid = (r >= 0) && tqex_expr::ColRowValid(mc.col, static_cast<uint64_t>(r));
        const bool cond = (as.fast_negate_null != 0u) ? col_valid : !col_valid;
        sv = cond ? as.fast_const_val : as.fast_const2_val;
        ok = cond ? (as.fast_const_valid != 0u) : (as.fast_const2_valid != 0u);
        return;
    }
    if (r >= 0) {
        const uint64_t ur = static_cast<uint64_t>(r);
        if (as.agg_op == TQEX_GAGG_OP_COUNT &&
            (as.fast_expr_kind == kZmFastExprNone || as.fast_expr_kind == kZmFastExprWidenCastCol)) {
            ok = tqex_expr::ColRowValid(mc.col, ur);
            return;
        }
        tqex_expr::LoadScalar64FromCol(mc.col, ur, sv, ok);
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
    if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
        ++acc.count;
        return;
    }
    uint64_t sv = 0ULL;
    bool ok = false;
    LoadFastZeroMatAggValue(as, mc, rids, sv, ok);
    if (!ok) return;
    ++acc.count;
    if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
        const int64_t ahi =
            (tqex_expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL;
        const uint64_t nlo = acc.val_lo + sv;
        acc.val_hi += ahi + ((nlo < acc.val_lo) ? 1LL : 0LL);
        acc.val_lo = nlo;
    } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
        const double cur = tqex_semantics::BitsToDouble(acc.val_lo);
        const double add = tqex_expr::Scalar64ToDouble(as.in_dt, sv);
        acc.val_lo = tqex_semantics::DoubleToBits(tqex_semantics::CanonicalizeF64(cur + add));
    } else if (as.agg_op == TQEX_GAGG_OP_MIN) {
        const uint64_t k = ScalarToOrderKey(as.in_dt, sv);
        if (k < acc.val_lo) acc.val_lo = k;
    } else if (as.agg_op == TQEX_GAGG_OP_MAX) {
        const uint64_t k = ScalarToOrderKey(as.in_dt, sv);
        if (k > acc.val_lo) acc.val_lo = k;
    }
}

__device__ inline void LoadZeroMatAggValue(const ZeroMatAggCtxDev &c, const ZeroMatAggSpecDev &as,
                                           const int32_t *rids, uint64_t &sv, TqexTcrI128 &v128,
                                           bool &ok) {
    sv = 0ULL;
    v128 = {0ULL, 0LL};
    ok = false;
    if (as.has_expr && as.expr) {
        if (as.fast_expr_kind == kZmFastExprConst) {
            sv = as.fast_const_val;
            ok = (as.fast_const_valid != 0u);
        } else if (as.fast_expr_kind != kZmFastExprNone) {
            LoadFastZeroMatAggValue(as, c.cols[as.col_idx], rids, sv, ok);
        } else {
            tqex_expr::ExprStrSlice sl{};
            EvalExprBundle(*as.expr, c.cols, rids, sv, sl, ok, c.ovf_flag);
        }
    } else {
        const auto &mc = c.cols[as.col_idx];
        const int32_t r = rids[mc.table_idx];
        if (r >= 0) {
            const uint64_t ur = static_cast<uint64_t>(r);
            ok = tqex_expr::ColRowValid(mc.col, ur);
            if (ok && mc.col.dtype == TQEX_TCR_I128) v128 = static_cast<const TqexTcrI128 *>(mc.col.data)[ur];
            else if (ok && mc.col.dtype != TQEX_TCR_VARCHAR) tqex_expr::LoadScalar64FromCol(mc.col, ur, sv, ok);
        }
    }
}

__device__ inline void AccumulateZeroMatRowToSlot(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                                  ZeroMatAggSlot *ga) {
    const int32_t prow = rids[c.num_tables - 1u];
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const auto &as = c.aggs[a];
        if (as.has_fmask && as.fmask && prow >= 0 && !RowIsValid(as.fmask, static_cast<uint64_t>(prow))) continue;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) { atomicAdd(reinterpret_cast<U64 *>(&ga[a].count), 1ULL); continue; }
        uint64_t sv = 0ULL; TqexTcrI128 v128{0ULL, 0LL}; bool ok = false;
        LoadZeroMatAggValue(c, as, rids, sv, v128, ok);
        if (!ok) continue;
        atomicAdd(reinterpret_cast<U64 *>(&ga[a].count), 1ULL);
        if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
            if (as.in_dt == TQEX_TCR_I128) AtomicAddSignedI128(&ga[a].val_lo, &ga[a].val_hi, v128.lo, v128.hi);
            else AtomicAddSignedI128(&ga[a].val_lo, &ga[a].val_hi, sv,
                                     (tqex_expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL);
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
            AtomicAddF64(&ga[a].val_lo, tqex_expr::Scalar64ToDouble(as.in_dt, sv));
        } else if (as.agg_op == TQEX_GAGG_OP_MIN) AtomicExtremumU64<true>(&ga[a].val_lo, ScalarToOrderKey(as.in_dt, sv));
        else if (as.agg_op == TQEX_GAGG_OP_MAX) AtomicExtremumU64<false>(&ga[a].val_lo, ScalarToOrderKey(as.in_dt, sv));
    }
}

__device__ inline void AccumulateZeroMatRowLocal(const ZeroMatAggCtxDev &c, const int32_t *rids,
                                                 ZeroMatAggSlot *reg_acc) {
    const int32_t prow = rids[c.num_tables - 1u];
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const auto &as = c.aggs[a];
        if (as.has_fmask && as.fmask && prow >= 0 && !RowIsValid(as.fmask, static_cast<uint64_t>(prow))) continue;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR) { ++reg_acc[a].count; continue; }
        uint64_t sv = 0ULL; TqexTcrI128 v128{0ULL, 0LL}; bool ok = false;
        LoadZeroMatAggValue(c, as, rids, sv, v128, ok);
        if (!ok) continue;
        ++reg_acc[a].count;
        if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
            const uint64_t alo = (as.in_dt == TQEX_TCR_I128) ? v128.lo : sv;
            const int64_t ahi = (as.in_dt == TQEX_TCR_I128)
                                    ? v128.hi
                                    : ((tqex_expr::IsSignedIntDType(as.in_dt) && static_cast<int64_t>(sv) < 0LL) ? -1LL : 0LL);
            const uint64_t nlo = reg_acc[a].val_lo + alo;
            reg_acc[a].val_hi += ahi + ((nlo < reg_acc[a].val_lo) ? 1LL : 0LL);
            reg_acc[a].val_lo = nlo;
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
            const double cur = tqex_semantics::BitsToDouble(reg_acc[a].val_lo);
            const double add = tqex_expr::Scalar64ToDouble(as.in_dt, sv);
            reg_acc[a].val_lo = tqex_semantics::DoubleToBits(tqex_semantics::CanonicalizeF64(cur + add));
        } else if (as.agg_op == TQEX_GAGG_OP_MIN) {
            const uint64_t k = ScalarToOrderKey(as.in_dt, sv);
            if (k < reg_acc[a].val_lo) reg_acc[a].val_lo = k;
        } else if (as.agg_op == TQEX_GAGG_OP_MAX) {
            const uint64_t k = ScalarToOrderKey(as.in_dt, sv);
            if (k > reg_acc[a].val_lo) reg_acc[a].val_lo = k;
        }
    }
}

__device__ inline void MergeOneZeroMatSlotToGlobal(const ZeroMatAggSpecDev &as,
                                                   const ZeroMatAggSlot &s, ZeroMatAggSlot &g) {
    if (s.count == 0ULL) return;
    atomicAdd(reinterpret_cast<U64 *>(&g.count), static_cast<U64>(s.count));
    if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
        AtomicAddSignedI128(&g.val_lo, &g.val_hi, s.val_lo, s.val_hi);
    } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
        AtomicAddF64(&g.val_lo, tqex_semantics::BitsToDouble(s.val_lo));
    } else if (as.agg_op == TQEX_GAGG_OP_MIN) {
        AtomicExtremumU64<true>(&g.val_lo, s.val_lo);
    } else if (as.agg_op == TQEX_GAGG_OP_MAX) {
        AtomicExtremumU64<false>(&g.val_lo, s.val_lo);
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
            reg_acc[a] = {(c.aggs[a].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
        }
    }

    __device__ inline void FlushHotGroup(const ZeroMatAggCtxDev &c) {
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
                    reg_acc[a] = {(c.aggs[a].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
                }
            } else if (smem_bytes >= c.num_aggs * sizeof(ZeroMatAggSlot)) {
                mode = 2u;
                s_slots = reinterpret_cast<ZeroMatAggSlot *>(smem_raw);
                if (tid < c.num_aggs) {
                    s_slots[tid] = {(c.aggs[tid].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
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
                s_slots[i] = {(c.aggs[i % na].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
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
                if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR || as.agg_op == TQEX_GAGG_OP_COUNT) {
                    if (tid == 0u) atomicAdd(reinterpret_cast<U64 *>(&c.states[a].count), static_cast<U64>(tot_cnt));
                    continue;
                }
                if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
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
                } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
                    s_red_lo[tid] = reg_acc[a].val_lo;
                    s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
                    __syncthreads();
                    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                        if (tid < st && s_red_hi[tid + st] != 0LL) {
                            if (s_red_hi[tid] == 0LL) {
                                s_red_lo[tid] = s_red_lo[tid + st];
                                s_red_hi[tid] = 1LL;
                            } else {
                                const double d = tqex_semantics::CanonicalizeF64(
                                    tqex_semantics::BitsToDouble(s_red_lo[tid]) +
                                    tqex_semantics::BitsToDouble(s_red_lo[tid + st]));
                                s_red_lo[tid] = tqex_semantics::DoubleToBits(d);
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
                    const bool is_min = (as.agg_op == TQEX_GAGG_OP_MIN);
                    s_red_lo[tid] = reg_acc[a].val_lo;
                    s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
                    __syncthreads();
                    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                        if (tid < st && s_red_hi[tid + st] != 0LL) {
                            if (s_red_hi[tid] == 0LL ||
                                (is_min ? (s_red_lo[tid + st] < s_red_lo[tid]) : (s_red_lo[tid + st] > s_red_lo[tid]))) {
                                s_red_lo[tid] = s_red_lo[tid + st];
                                s_red_hi[tid] = 1LL;
                            }
                        }
                        __syncthreads();
                    }
                    if (tid == 0u && s_red_hi[0] != 0LL) {
                        ZeroMatAggSlot merged{s_red_lo[0], 0LL, tot_cnt};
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
            tqex_expr::ExprStrSlice sl{};
            bool ok = false;
            EvalExprBundle(*c.keys[0].expr, c.cols, rids, v, sl, ok, c.ovf_flag);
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

__global__ void FinalizeZeroMatRepRowsKernel(const int32_t *greps, uint32_t num_tables,
                                             uint64_t ng, uint32_t *rep_o) {
    TQEX_HJ_GSTRIDE(g, ng) {
        const int32_t *rids = greps + static_cast<size_t>(g) * kMaxTablesInChain;
        rep_o[g] = static_cast<uint32_t>(rids[num_tables - 1u]);
    }
}

__global__ void InitZeroMatStatesKernel(ZeroMatAggSlot *st, uint64_t cap,
                                        const ZeroMatAggSpecDev *aggs, uint32_t na) {
    TQEX_HJ_GSTRIDE(i, cap * na) {
        st[i] = {(aggs[i % na].agg_op == TQEX_GAGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
    }
}

__global__ void FinalizeZeroMatAggColKernel(const ZeroMatAggSlot *st, uint64_t ng, uint32_t na,
                                            uint32_t ai, int32_t op, uint8_t idt, uint8_t odt,
                                            void *dst, uint64_t *vb, uint32_t *any_n) {
    TQEX_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const auto &s = st[g * na + ai]; bool ok = true;
            if (op == TQEX_GAGG_OP_COUNT_STAR || op == TQEX_GAGG_OP_COUNT) tqex_expr::StoreScalar64ToCol(dst, odt, g, s.count);
            else if (s.count == 0ULL) {
                ok = false; hn = true;
                if (odt == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst)[g] = {0ULL, 0LL};
                else tqex_expr::StoreScalar64ToCol(dst, odt, g, 0ULL);
            } else if (op == TQEX_GAGG_OP_SUM_I128) {
                if (odt == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst)[g] = {s.val_lo, s.val_hi};
                else tqex_expr::StoreScalar64ToCol(dst, odt, g, s.val_lo);
            } else if (op == TQEX_GAGG_OP_SUM_F64 || op == TQEX_GAGG_OP_AVG) {
                const double dv = tqex_semantics::BitsToDouble(s.val_lo) / (op == TQEX_GAGG_OP_AVG ? static_cast<double>(s.count) : 1.0);
                if (odt == TQEX_TCR_F32) static_cast<float *>(dst)[g] = static_cast<float>(dv); else static_cast<double *>(dst)[g] = dv;
            } else tqex_expr::StoreScalar64ToCol(dst, odt, g, OrderKeyToScalar(idt, s.val_lo));
            if (ok) m |= (1ULL << (g - b));
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
    }
}

__global__ void FinalizeZeroMatFixedKeyKernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                              void *dst, uint64_t *vb, uint32_t *any_n, uint32_t *rep_o) {
    const auto &ks = c.keys[ki];
    TQEX_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
            if (rep_o && ki == 0u) rep_o[g] = static_cast<uint32_t>(rids[c.num_tables - 1u]);
            bool ok = false;
            if (ks.is_expr) {
                uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{};
                EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
                tqex_expr::StoreScalar64ToCol(dst, ks.dtype, g, ok ? v : 0ULL);
            } else {
                const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
                ok = (r >= 0) && KeyRowIsValid(kc, static_cast<uint64_t>(r));
                if (kc.dtype == TQEX_TCR_I128) {
                    static_cast<TqexTcrI128 *>(dst)[g] = ok ? static_cast<const TqexTcrI128 *>(kc.data)[r] : TqexTcrI128{0ULL, 0LL};
                } else {
                    uint64_t v = 0ULL;
                    if (ok) {
                        const uint64_t ur = static_cast<uint64_t>(r);
                        if (kc.fixed_width != 0u) {
                            if (kc.dtype == TQEX_TCR_F32) v = tqex_semantics::FloatToBits(static_cast<const float *>(kc.data)[ur]);
                            else if (kc.dtype == TQEX_TCR_F64) v = tqex_semantics::DoubleToBits(static_cast<const double *>(kc.data)[ur]);
                            else if (tqex_expr::IsSignedIntDType(static_cast<uint8_t>(kc.dtype))) v = static_cast<uint64_t>(LoadSignedI64(kc, ur));
                            else v = LoadUnsignedU64(kc, ur);
                        } else {
                            tqex_expr::LoadScalar64FromCol(c.cols[ks.col_idx].col, ur, v, ok);
                        }
                    }
                    tqex_expr::StoreScalar64ToCol(dst, ks.dtype, g, ok ? v : 0ULL);
                }
            }
            if (ok) m |= (1ULL << (g - b)); else hn = true;
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
    }
}

__global__ void FinalizeZeroMatStrKeyPass1Kernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                                 uint32_t *lens, uint64_t *vb, uint32_t *any_n,
                                                 U64 *tot_b, uint32_t *rep_o) {
    const auto &ks = c.keys[ki];
    TQEX_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; U64 wb = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
            if (rep_o && ki == 0u) rep_o[g] = static_cast<uint32_t>(rids[c.num_tables - 1u]);
            bool ok = false; uint32_t len = 0u;
            if (ks.is_expr) {
                uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{};
                EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
                if (ok) len = sl.len;
            } else {
                const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
                ok = (r >= 0) && KeyRowIsValid(kc, static_cast<uint64_t>(r));
                if (ok) { uint64_t pf = 0ULL; (void)HashAndPrefixString(kc.str, static_cast<uint64_t>(r), len, pf); }
            }
            lens[g] = len; wb += len;
            if (ok) m |= (1ULL << (g - b)); else hn = true;
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
        if (wb > 0ULL) atomicAdd(tot_b, wb);
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) lens[ng] = 0u;
}

__global__ void FinalizeZeroMatStrKeyPass2Kernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                                 const uint32_t *offs, uint8_t *chars) {
    const auto &ks = c.keys[ki];
    TQEX_HJ_GSTRIDE(g, ng) {
        const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
        uint8_t *dst = chars + offs[g];
        if (ks.is_expr) {
            uint64_t v = 0ULL; tqex_expr::ExprStrSlice sl{}; bool ok = false;
            EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
            if (ok && sl.ptr) for (uint32_t i = 0u; i < sl.len; ++i) dst[i] = sl.ptr[i];
        } else {
            const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
            if (r >= 0 && KeyRowIsValid(kc, static_cast<uint64_t>(r))) {
                JoinStringByteCursor cur; cur.Init(kc.str, static_cast<uint64_t>(r));
                uint32_t p = 0u; uint8_t b = 0u;
                while (cur.NextByte(b)) dst[p++] = b;
            }
        }
    }
}

struct PreparedZeroMatHost {
    bool enabled = false;
    uint32_t num_tables = 2u, nk = 0u, na = 0u;
    uint64_t gcap = 1ULL, ht_cap = 1ULL;
    std::vector<ZeroMatKeySpecDev> keys;
    std::vector<JoinKeyColumnDevice> rkcols;
    std::vector<uint8_t> rktbl;
    std::vector<InlineExprBundle> kexprs, aexprs;
    std::vector<int32_t> kexpr_idx, aexpr_idx;
    std::vector<ZeroMatAggSpecDev> aggs;
    const uint64_t *gfmask = nullptr;
};

inline bool IsNoopWidenCast64(uint8_t src_dt, uint8_t dst_dt, uint8_t flags) {
    if ((flags & tqex_expr_cast::kLogicalCast) != 0u) return false;
    if (src_dt == dst_dt) return src_dt != TQEX_TCR_VARCHAR && src_dt != TQEX_TCR_I128;
    if (tqex_expr::IsSignedIntDType(src_dt) && tqex_expr::IsSignedIntDType(dst_dt)) {
        return FixedWidth(dst_dt) >= FixedWidth(src_dt);
    }
    if (tqex_expr::IsUnsignedIntDType(src_dt) && tqex_expr::IsUnsignedIntDType(dst_dt)) {
        return FixedWidth(dst_dt) >= FixedWidth(src_dt);
    }
    if (tqex_expr::IsUnsignedIntDType(src_dt) && tqex_expr::IsSignedIntDType(dst_dt)) {
        return FixedWidth(dst_dt) > FixedWidth(src_dt);
    }
    return false;
}

inline void TryClassifyFastZeroMatExpr(const InlineExprBundle &b,
                                       const std::vector<TqexTcrColumnView> &cflat,
                                       ZeroMatAggSpecDev &d) {
    const TqexExprProgramDesc &p = b.prog;
    if (b.meta.uses_varchar || b.meta.uses_int128 || p.output_dtype == TQEX_TCR_VARCHAR ||
        p.output_dtype == TQEX_TCR_I128 || p.num_instructions == 0u || p.num_instructions > 8u ||
        p.output_reg >= 16u) {
        return;
    }
    enum ZmRegKind : uint8_t {
        kZmRegUnk = 0u,
        kZmRegCol = 1u,
        kZmRegConst = 2u,
        kZmRegIsNull = 3u,
        kZmRegCoalesce = 4u,
        kZmRegCaseNull = 5u
    };
    struct ZmRegState {
        ZmRegKind kind = kZmRegUnk;
        uint32_t col = 0u;
        uint8_t dt = 0u;
        uint8_t negate = 0u;
        uint8_t v1 = 0u;
        uint8_t v2 = 0u;
        uint64_t c1 = 0ULL;
        uint64_t c2 = 0ULL;
    };
    ZmRegState regs[16]{};
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const auto &ins = p.instructions[pc];
        if (ins.dst_reg >= 16u) return;
        ZmRegState next{};
        switch (ins.opcode) {
        case TQEX_EOP_COLUMN: {
            if (ins.src0_reg >= cflat.size()) return;
            const uint8_t cdt = static_cast<uint8_t>(cflat[ins.src0_reg].dtype);
            if (cdt == TQEX_TCR_VARCHAR || cdt == TQEX_TCR_I128) return;
            next.kind = kZmRegCol;
            next.col = ins.src0_reg;
            next.dt = cdt;
            break;
        }
        case TQEX_EOP_CONSTANT: {
            uint64_t cv = 0ULL;
            bool cok = false;
            tqex_expr::EvalConstScalar64(ins, cv, cok);
            next.kind = kZmRegConst;
            next.dt = ins.result_type;
            next.c1 = cv;
            next.v1 = cok ? 1u : 0u;
            break;
        }
        case TQEX_EOP_REFERENCE: {
            if (ins.src0_reg >= 16u) return;
            next = regs[ins.src0_reg];
            break;
        }
        case TQEX_EOP_CAST: {
            if (ins.src0_reg >= 16u) return;
            const ZmRegState &src = regs[ins.src0_reg];
            if ((src.kind == kZmRegCol || src.kind == kZmRegConst ||
                 src.kind == kZmRegCoalesce || src.kind == kZmRegCaseNull) &&
                IsNoopWidenCast64(src.dt, ins.result_type, ins.flags)) {
                next = src;
                next.dt = ins.result_type;
            } else {
                return;
            }
            break;
        }
        case TQEX_EOP_IS_NULL:
        case TQEX_EOP_IS_NOT_NULL: {
            if (ins.src0_reg >= 16u) return;
            const ZmRegState &src = regs[ins.src0_reg];
            if (src.kind != kZmRegCol) return;
            next.kind = kZmRegIsNull;
            next.col = src.col;
            next.dt = TQEX_TCR_BOOL;
            next.negate = (ins.opcode == TQEX_EOP_IS_NOT_NULL) ? 1u : 0u;
            break;
        }
        case TQEX_EOP_COALESCE: {
            if (ins.src0_reg >= 16u || ins.src1_reg >= 16u) return;
            const ZmRegState &lhs = regs[ins.src0_reg];
            const ZmRegState &rhs = regs[ins.src1_reg];
            if (lhs.kind == kZmRegCol && rhs.kind == kZmRegConst &&
                lhs.dt == ins.result_type && rhs.dt == ins.result_type) {
                next.kind = kZmRegCoalesce;
                next.col = lhs.col;
                next.dt = ins.result_type;
                next.c1 = rhs.c1;
                next.v1 = rhs.v1;
            } else {
                return;
            }
            break;
        }
        case TQEX_EOP_CASE_WHEN: {
            if (ins.src0_reg >= 16u || ins.src1_reg >= 16u || ins.src2_reg >= 16u) return;
            const ZmRegState &cond = regs[ins.src0_reg];
            const ZmRegState &tv = regs[ins.src1_reg];
            const ZmRegState &ev = regs[ins.src2_reg];
            if (cond.kind != kZmRegIsNull) return;
            if (tv.kind == kZmRegConst && ev.kind == kZmRegConst &&
                tv.dt == ins.result_type && ev.dt == ins.result_type) {
                next.kind = kZmRegCaseNull;
                next.col = cond.col;
                next.dt = ins.result_type;
                next.negate = cond.negate;
                next.c1 = tv.c1;
                next.v1 = tv.v1;
                next.c2 = ev.c1;
                next.v2 = ev.v1;
            } else if (cond.negate != 0u && tv.kind == kZmRegCol && tv.col == cond.col &&
                       ev.kind == kZmRegConst && tv.dt == ins.result_type &&
                       ev.dt == ins.result_type) {
                next.kind = kZmRegCoalesce;
                next.col = tv.col;
                next.dt = ins.result_type;
                next.c1 = ev.c1;
                next.v1 = ev.v1;
            } else if (cond.negate == 0u && ev.kind == kZmRegCol && ev.col == cond.col &&
                       tv.kind == kZmRegConst && ev.dt == ins.result_type &&
                       tv.dt == ins.result_type) {
                next.kind = kZmRegCoalesce;
                next.col = ev.col;
                next.dt = ins.result_type;
                next.c1 = tv.c1;
                next.v1 = tv.v1;
            } else {
                return;
            }
            break;
        }
        default:
            return;
        }
        regs[ins.dst_reg] = next;
    }
    const ZmRegState &out = regs[p.output_reg];
    if (out.dt != p.output_dtype) return;
    if (out.kind == kZmRegConst) {
        d.fast_expr_kind = kZmFastExprConst;
        d.fast_const_val = out.c1;
        d.fast_const_valid = out.v1;
    } else if (out.kind == kZmRegCol) {
        d.col_idx = out.col;
        d.fast_expr_kind = kZmFastExprWidenCastCol;
    } else if (out.kind == kZmRegCoalesce) {
        d.col_idx = out.col;
        d.fast_expr_kind = kZmFastExprCoalesceColConst;
        d.fast_const_val = out.c1;
        d.fast_const_valid = out.v1;
    } else if (out.kind == kZmRegCaseNull) {
        d.col_idx = out.col;
        d.fast_expr_kind = kZmFastExprCaseNullConst;
        d.fast_negate_null = out.negate;
        d.fast_const_val = out.c1;
        d.fast_const_valid = out.v1;
        d.fast_const2_val = out.c2;
        d.fast_const2_valid = out.v2;
    }
}

int32_t PrepareZeroMatHost(const TqexJoinPlanDesc *plan, TqexJoinResultDesc *res,
                           const std::vector<TqexTcrColumnView> &cflat,
                           const std::vector<uint8_t> &ctbl, uint32_t ntables, OwnedTempPool &pool,
                           PreparedZeroMatHost &o) {
    o = {};
    if (!plan->enable_zero_mat_agg_sink) return TQEX_JOIN_OK;
    const auto *ap = plan->chained_agg_plan_or_null; auto *ar = res->chained_agg_result_or_null;
    TQEX_HJ_CHK(!ap || !ar || ap->num_keys > TQEX_GROUPED_AGG_MAX_KEYS || ap->num_aggs == 0u ||
                ap->num_aggs > TQEX_GROUPED_AGG_MAX_AGGS || !ap->aggs || !ar->out_agg_cols ||
                (ap->num_keys > 0u && !ap->keys), TQEX_JOIN_ERR_INVALID_ARG);
    TQEX_HJ_CHK(ap->num_keys > 0u && ar->capacity_groups == 0ULL, TQEX_JOIN_ERR_BUFFER_TOO_SMALL);
    o.enabled = true; o.num_tables = ntables; o.nk = ap->num_keys; o.na = ap->num_aggs;
    o.gfmask = ap->d_global_filter_bitmask_or_null;
    o.gcap = o.nk ? std::max<uint64_t>(1ULL, ar->capacity_groups) : 1ULL;
    o.ht_cap = o.nk ? NextPow2(std::max<uint64_t>(128ULL, o.gcap * 2ULL)) : 1ULL;
    o.keys.resize(o.nk); o.rkcols.resize(o.nk); o.rktbl.assign(o.nk, 0u); o.kexpr_idx.assign(o.nk, -1);

    for (uint32_t k = 0u; k < o.nk; ++k) {
        const auto &ks = ap->keys[k];
        TQEX_HJ_CHK(ks.collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
        o.keys[k] = {};
        if (ks.is_expr) {
            TQEX_HJ_CHK(!ks.expr_program_or_null, TQEX_JOIN_ERR_INVALID_ARG);
            InlineExprBundle b{}; b.prog = *ks.expr_program_or_null;
            const int32_t rc = ValidateMultiTableExpr(ks.expr_program_or_null, cflat, -1, b.meta);
            if (rc != TQEX_JOIN_OK) return rc;
            o.keys[k].is_expr = 1u; o.keys[k].dtype = b.prog.output_dtype;
            o.kexpr_idx[k] = static_cast<int32_t>(o.kexprs.size()); o.kexprs.push_back(b);
        } else {
            TQEX_HJ_CHK(ks.col_idx >= cflat.size(), TQEX_JOIN_ERR_INVALID_ARG);
            const int32_t rc = BuildJoinKeyColumnDev(cflat[ks.col_idx], cflat[ks.col_idx].row_count, 1u, pool, o.rkcols[k]);
            if (rc != TQEX_JOIN_OK) return rc;
            o.rktbl[k] = ctbl[ks.col_idx]; o.keys[k].col_idx = ks.col_idx;
            o.keys[k].dtype = static_cast<uint8_t>(cflat[ks.col_idx].dtype);
        }
        TQEX_HJ_CHK(ar->out_key_cols && ar->out_key_cols[k].dtype != static_cast<int32_t>(o.keys[k].dtype), TQEX_JOIN_ERR_INVALID_ARG);
    }
    o.aggs.resize(o.na); o.aexpr_idx.assign(o.na, -1);
    for (uint32_t a = 0u; a < o.na; ++a) {
        const auto &as = ap->aggs[a];
        TQEX_HJ_CHK(as.collation_is_non_binary != 0u, TQEX_JOIN_ERR_NON_BINARY_COLLATION);
        TQEX_HJ_CHK(as.val_transform != TQEX_GAGG_VAL_IDENTITY, TQEX_JOIN_ERR_UNSUPPORTED);
        TQEX_HJ_CHK(as.agg_op < TQEX_GAGG_OP_COUNT_STAR || as.agg_op > TQEX_GAGG_OP_MAX, TQEX_JOIN_ERR_UNSUPPORTED);
        const int32_t out_dt = ar->out_agg_cols[a].dtype;
        ZeroMatAggSpecDev d{};
        d.agg_op = as.agg_op;
        d.out_dt = static_cast<uint8_t>(out_dt);
        d.has_fmask = as.has_filter_mask ? uint8_t(1u) : uint8_t(0u);
        d.fmask = as.d_filter_bitmask_or_null;
        if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            if (as.has_expr_input) {
                TQEX_HJ_CHK(!as.expr_input_or_null, TQEX_JOIN_ERR_INVALID_ARG);
                InlineExprBundle b{}; b.prog = *as.expr_input_or_null;
                const int32_t rc = ValidateMultiTableExpr(as.expr_input_or_null, cflat, -1, b.meta);
                if (rc != TQEX_JOIN_OK) return rc;
                d.has_expr = 1u; d.in_dt = b.prog.output_dtype;
                TryClassifyFastZeroMatExpr(b, cflat, d);
                o.aexpr_idx[a] = static_cast<int32_t>(o.aexprs.size()); o.aexprs.push_back(b);
            } else {
                TQEX_HJ_CHK(as.value_col_idx >= cflat.size(), TQEX_JOIN_ERR_INVALID_ARG);
                d.col_idx = as.value_col_idx; d.in_dt = static_cast<uint8_t>(cflat[as.value_col_idx].dtype);
            }
            TQEX_HJ_CHK(((as.agg_op >= TQEX_GAGG_OP_SUM_I128) && (d.in_dt == TQEX_TCR_VARCHAR || d.in_dt == TQEX_TCR_I128)) ||
                        (as.agg_op == TQEX_GAGG_OP_SUM_I128 && (d.in_dt == TQEX_TCR_F32 || d.in_dt == TQEX_TCR_F64)),
                        TQEX_JOIN_ERR_UNSUPPORTED);
        }
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR || as.agg_op == TQEX_GAGG_OP_COUNT) {
            TQEX_HJ_CHK(out_dt != TQEX_TCR_I64 && out_dt != TQEX_TCR_U64, TQEX_JOIN_ERR_INVALID_ARG);
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_I128) {
            TQEX_HJ_CHK(out_dt != TQEX_TCR_I128 && out_dt != TQEX_TCR_I64, TQEX_JOIN_ERR_UNSUPPORTED);
        } else if (as.agg_op == TQEX_GAGG_OP_SUM_F64 || as.agg_op == TQEX_GAGG_OP_AVG) {
            TQEX_HJ_CHK(out_dt != TQEX_TCR_F64 && out_dt != TQEX_TCR_F32, TQEX_JOIN_ERR_UNSUPPORTED);
        } else {
            TQEX_HJ_CHK(out_dt != static_cast<int32_t>(d.in_dt), TQEX_JOIN_ERR_INVALID_ARG);
        }
        o.aggs[a] = d;
    }
    return TQEX_JOIN_OK;
}

size_t ZeroMatFinalizeReserveBytes(const PreparedZeroMatHost &z) {
    if (!z.enabled) return 0u;
    size_t sb = 0u;
    (void)tqex_tcr_prim::ExclusiveSum(nullptr, sb, static_cast<const uint32_t *>(nullptr),
                                      static_cast<uint32_t *>(nullptr), static_cast<size_t>(z.gcap) + 1u, nullptr);
    size_t res = 0u;
    (void)AddAligned(res, 1u, sizeof(U64));
    (void)AddAligned(res, z.gcap + 1ULL, sizeof(uint32_t));
    (void)AddAligned(res, std::max<size_t>(4096u, sb), 1u);
    return res;
}

bool AddZeroMatScratch(const PreparedZeroMatHost &z, size_t &need) {
    if (!z.enabled) return true;
    size_t sb = 0u;
    (void)tqex_tcr_prim::ExclusiveSum(nullptr, sb, static_cast<const uint32_t *>(nullptr),
                                      static_cast<uint32_t *>(nullptr), static_cast<size_t>(z.gcap) + 1u, nullptr);
    return AddAligned(need, z.nk, sizeof(ZeroMatKeySpecDev)) && AddAligned(need, z.nk, sizeof(JoinKeyColumnDevice)) &&
           AddAligned(need, z.nk, 1u) && AddAligned(need, z.kexprs.size(), sizeof(InlineExprBundle)) &&
           AddAligned(need, z.na, sizeof(ZeroMatAggSpecDev)) && AddAligned(need, z.aexprs.size(), sizeof(InlineExprBundle)) &&
           AddAligned(need, z.ht_cap, sizeof(ZeroMatGroupSlot)) && AddAligned(need, z.gcap * kMaxTablesInChain, sizeof(int32_t)) &&
           AddAligned(need, z.gcap * z.na, sizeof(ZeroMatAggSlot)) && AddAligned(need, 4u, sizeof(uint32_t)) &&
           AddAligned(need, z.gcap + 1ULL, sizeof(uint32_t)) && AddAligned(need, std::max<size_t>(4096u, sb), 1u);
}

int32_t SetupZeroMatDevice(PreparedZeroMatHost &z, const MultiTableColDev *d_cols, uint32_t *d_ovf,
                           BumpAlloc &ba, hipStream_t st, ZeroMatAggCtxDev &c) {
    std::memset(&c, 0, sizeof(c));
    if (!z.enabled) return TQEX_JOIN_OK;
    auto *dk = z.kexprs.empty() ? nullptr : ba.Alloc<InlineExprBundle>(z.kexprs.size());
    auto *da = z.aexprs.empty() ? nullptr : ba.Alloc<InlineExprBundle>(z.aexprs.size());
    auto *dkeys = z.nk ? ba.Alloc<ZeroMatKeySpecDev>(z.nk) : nullptr;
    auto *drk = z.nk ? ba.Alloc<JoinKeyColumnDevice>(z.nk) : nullptr;
    auto *drt = z.nk ? ba.Alloc<uint8_t>(z.nk) : nullptr;
    auto *daggs = ba.Alloc<ZeroMatAggSpecDev>(z.na);
    auto *dgsl = z.nk ? ba.Alloc<ZeroMatGroupSlot>(z.ht_cap) : nullptr;
    auto *dgrp = z.nk ? ba.Alloc<int32_t>(z.gcap * kMaxTablesInChain) : nullptr;
    auto *dst = ba.Alloc<ZeroMatAggSlot>(z.gcap * z.na);
    auto *dctrl = ba.Alloc<uint32_t>(4u);
    TQEX_HJ_CHK(!daggs || !dst || !dctrl || (!z.kexprs.empty() && !dk) || (!z.aexprs.empty() && !da) ||
                (z.nk && (!dkeys || !drk || !drt || !dgsl || !dgrp)), TQEX_JOIN_ERR_DEVICE_ALLOC);
    for (uint32_t k = 0u; k < z.nk; ++k) if (z.kexpr_idx[k] >= 0) z.keys[k].expr = dk + z.kexpr_idx[k];
    for (uint32_t a = 0u; a < z.na; ++a) if (z.aexpr_idx[a] >= 0) z.aggs[a].expr = da + z.aexpr_idx[a];
    TQEX_HJ_CHK(!H2DAsync(dk, z.kexprs.data(), z.kexprs.size(), st) || !H2DAsync(da, z.aexprs.data(), z.aexprs.size(), st) ||
                !H2DAsync(dkeys, z.keys.data(), z.nk, st) || !H2DAsync(drk, z.rkcols.data(), z.nk, st) ||
                !H2DAsync(drt, z.rktbl.data(), z.nk, st) || (z.nk && !ZeroAsync(dgsl, z.ht_cap, st)) ||
                !H2DAsync(daggs, z.aggs.data(), z.na, st) || !ZeroAsync(dctrl, 4u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    InitZeroMatStatesKernel<<<GridFor(z.gcap * z.na), kBlockThreads, 0, st>>>(dst, z.gcap, daggs, z.na);
    TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    c = {z.num_tables, z.nk, z.na, z.gcap, z.ht_cap - 1ULL, d_cols, drk, drt, dkeys, daggs,
         z.gfmask, dgsl, dgrp, dst, dctrl, dctrl + 1u, d_ovf};
    return TQEX_JOIN_OK;
}

int32_t FinalizeZeroMatHost(const PreparedZeroMatHost &z, const ZeroMatAggCtxDev &c,
                            TqexGroupAggResultDesc *ar, BumpAlloc &ba, hipStream_t st) {
    if (!z.enabled) return TQEX_JOIN_OK;
    uint32_t hc[2]{0u, 0u};
    TQEX_HJ_CHK(HipFail(hipMemcpyAsync(hc, c.num_groups, sizeof(hc), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    if (hc[1] != 0u || (z.nk > 0u && hc[0] > z.gcap)) { ar->out_num_groups = hc[0]; return TQEX_JOIN_ERR_BUFFER_TOO_SMALL; }
    const uint64_t ng = z.nk ? static_cast<uint64_t>(hc[0]) : 1ULL;
    ar->out_num_groups = ng;
    ar->executed_variant = z.nk ? TQEX_GAGG_VARIANT_A4_GLOBAL_HASH : TQEX_GAGG_VARIANT_A0_TREE_RLE;
    ar->spill_triggered = 0u; ar->partitions_processed = 1u;
    if (ng == 0ULL) {
        if (ar->out_key_cols) {
            bool need_sync = false;
            for (uint32_t k = 0u; k < z.nk; ++k) {
                auto &okc = ar->out_key_cols[k];
                okc.row_count = 0ULL;
                okc.has_nulls = 0u;
                if (okc.dtype == TQEX_TCR_VARCHAR) {
                    okc.byte_count = 0ULL;
                    if (okc.offsets != nullptr) {
                        TQEX_HJ_CHK(!ZeroAsync(okc.offsets, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                        need_sync = true;
                    }
                }
            }
            if (need_sync) {
                TQEX_HJ_CHK(HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            }
        }
        for (uint32_t a = 0u; a < z.na; ++a) { ar->out_agg_cols[a].row_count = 0ULL; ar->out_agg_cols[a].has_nulls = 0u; }
        return TQEX_JOIN_OK;
    }

    uint32_t *d_any = c.num_groups + 2u;
    auto *d_stot = ba.Alloc<U64>(1u); auto *d_slen = ba.Alloc<uint32_t>(ng + 1ULL);
    size_t scan_tb = 0u;
    (void)tqex_tcr_prim::ExclusiveSum(nullptr, scan_tb, d_slen, d_slen, static_cast<size_t>(ng) + 1u, st);
    void *d_stmp = ba.AllocBytes(std::max<size_t>(256u, scan_tb));
    TQEX_HJ_CHK(!d_stot || !d_slen || !d_stmp, TQEX_JOIN_ERR_DEVICE_ALLOC);

    if (ar->out_key_cols) {
        for (uint32_t k = 0u; k < z.nk; ++k) {
            auto &okc = ar->out_key_cols[k]; uint32_t hn = 0u;
            TQEX_HJ_CHK(!ZeroAsync(d_any, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            if (okc.dtype == TQEX_TCR_VARCHAR) {
                TQEX_HJ_CHK(!okc.offsets, TQEX_JOIN_ERR_INVALID_ARG);
                TQEX_HJ_CHK(!ZeroAsync(d_stot, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                FinalizeZeroMatStrKeyPass1Kernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
                    c, ng, k, d_slen, okc.valid_bits, d_any, d_stot, ar->d_rep_row_ids_out);
                U64 htot = 0ULL;
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&htot, d_stot, sizeof(htot), hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) || HipFail(hipStreamSynchronize(st)),
                            TQEX_JOIN_ERR_KERNEL_LAUNCH);
                if (htot > 0ULL && ((okc.byte_count > 0ULL && htot > okc.byte_count) ||
                                    (okc.byte_count == 0ULL && !okc.data))) {
                    okc.byte_count = htot;
                    return TQEX_JOIN_ERR_BUFFER_TOO_SMALL;
                }
                TQEX_HJ_CHK(htot > 0ULL && !okc.data, TQEX_JOIN_ERR_INVALID_ARG);
                size_t tb = scan_tb;
                TQEX_HJ_CHK(HipFail(tqex_tcr_prim::ExclusiveSum(d_stmp, tb, d_slen, okc.offsets, static_cast<size_t>(ng) + 1u, st)) ||
                            (okc.lengths && HipFail(hipMemcpyAsync(okc.lengths, d_slen, ng * sizeof(uint32_t), hipMemcpyDeviceToDevice, st))),
                            TQEX_JOIN_ERR_KERNEL_LAUNCH);
                if (htot) FinalizeZeroMatStrKeyPass2Kernel<<<GridFor(ng), kBlockThreads, 0, st>>>(c, ng, k, okc.offsets, static_cast<uint8_t *>(okc.data));
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
                okc.byte_count = htot;
            } else {
                TQEX_HJ_CHK(!okc.data, TQEX_JOIN_ERR_INVALID_ARG);
                FinalizeZeroMatFixedKeyKernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
                    c, ng, k, okc.data, okc.valid_bits, d_any, ar->d_rep_row_ids_out);
                TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
            }
            okc.row_count = ng; okc.has_nulls = hn ? 1u : 0u;
        }
    } else if (ar->d_rep_row_ids_out != nullptr && z.nk > 0u) {
        FinalizeZeroMatRepRowsKernel<<<GridFor(ng), kBlockThreads, 0, st>>>(
            c.greps, c.num_tables, ng, ar->d_rep_row_ids_out);
        TQEX_HJ_CHK(HipFail(hipGetLastError()), TQEX_JOIN_ERR_KERNEL_LAUNCH);
    }
    for (uint32_t a = 0u; a < z.na; ++a) {
        auto &oac = ar->out_agg_cols[a]; uint32_t hn = 0u;
        TQEX_HJ_CHK(!oac.data, TQEX_JOIN_ERR_INVALID_ARG);
        TQEX_HJ_CHK(!ZeroAsync(d_any, 1u, st), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        FinalizeZeroMatAggColKernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
            c.states, ng, z.na, a, z.aggs[a].agg_op, z.aggs[a].in_dt, z.aggs[a].out_dt, oac.data, oac.valid_bits, d_any);
        TQEX_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipStreamSynchronize(st)), TQEX_JOIN_ERR_KERNEL_LAUNCH);
        oac.row_count = ng; oac.has_nulls = hn ? 1u : 0u;
    }
    return TQEX_JOIN_OK;
}
