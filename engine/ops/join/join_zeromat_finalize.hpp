// SPDX-License-Identifier: Apache-2.0
// Zero-materialization Join->Agg initialization & finalization kernels and host lifecycle
// helpers (included solely by join_probe_core.hip inside namespace tenzza::join::core).
#pragma once

__global__ void FinalizeZeroMatRepRowsKernel(const int32_t *greps, uint32_t num_tables,
                                             uint64_t ng, uint32_t *rep_o) {
    TENZZA_HJ_GSTRIDE(g, ng) {
        const int32_t *rids = greps + static_cast<size_t>(g) * kMaxTablesInChain;
        rep_o[g] = static_cast<uint32_t>(rids[num_tables - 1u]);
    }
}

__global__ void InitZeroMatStatesKernel(ZeroMatAggSlot *st, uint64_t cap,
                                        const ZeroMatAggSpecDev *aggs, uint32_t na) {
    TENZZA_HJ_GSTRIDE(i, cap * na) {
        st[i] = {(aggs[i % na].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
    }
}

__global__ void FinalizeZeroMatAggColKernel(const ZeroMatAggSlot *st, uint64_t ng, uint32_t na,
                                            uint32_t ai, int32_t op, uint8_t idt, uint8_t odt,
                                            void *dst, uint64_t *vb, uint32_t *any_n) {
    TENZZA_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const auto &s = st[g * na + ai]; bool ok = true;
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) tenzza::expr::StoreScalar64ToCol(dst, odt, g, s.count);
            else if (s.count == 0ULL) {
                ok = false; hn = true;
                if (odt == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst)[g] = {0ULL, 0LL};
                else tenzza::expr::StoreScalar64ToCol(dst, odt, g, 0ULL);
            } else if (op == TENZZA_AGG_OP_SUM_I128) {
                if (odt == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(dst)[g] = {s.val_lo, s.val_hi};
                else tenzza::expr::StoreScalar64ToCol(dst, odt, g, s.val_lo);
            } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
                const double dv = tenzza::runtime::semantics::BitsToDouble(s.val_lo) / (op == TENZZA_AGG_OP_AVG ? static_cast<double>(s.count) : 1.0);
                if (odt == TENZZA_DTYPE_F32) {
                    static_cast<float *>(dst)[g] =
                        tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(dv));
                } else {
                    static_cast<double *>(dst)[g] =
                        tenzza::runtime::semantics::CanonicalizeF64(dv);
                }
            } else tenzza::expr::StoreScalar64ToCol(dst, odt, g, OrderKeyToScalar(idt, s.val_lo));
            if (ok) m |= (1ULL << (g - b));
        }
        if (vb) vb[w] = m;
        if (hn && any_n) atomicOr(any_n, 1u);
    }
}

__global__ void FinalizeZeroMatFixedKeyKernel(ZeroMatAggCtxDev c, uint64_t ng, uint32_t ki,
                                              void *dst, uint64_t *vb, uint32_t *any_n, uint32_t *rep_o) {
    const auto &ks = c.keys[ki];
    TENZZA_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
            if (rep_o && ki == 0u) rep_o[g] = static_cast<uint32_t>(rids[c.num_tables - 1u]);
            bool ok = false;
            if (ks.is_expr) {
                uint64_t v = 0ULL; tenzza::expr::ExprStrSlice sl{};
                if (!EvalZeroMatTinyExpr64(ks.tiny_expr, ks.tiny_tbl_idx, rids, v, ok, nullptr)) {
                    EvalExprBundle(*ks.expr, c.cols, rids, v, sl, ok, nullptr);
                }
                tenzza::expr::StoreScalar64ToCol(dst, ks.dtype, g, ok ? v : 0ULL);
            } else {
                const auto &kc = c.raw_kcols[ki]; const int32_t r = rids[c.raw_ktbl[ki]];
                ok = (r >= 0) && KeyRowIsValid(kc, static_cast<uint64_t>(r));
                if (kc.dtype == TENZZA_DTYPE_I128) {
                    static_cast<TenzzaI128 *>(dst)[g] = ok ? static_cast<const TenzzaI128 *>(kc.data)[r] : TenzzaI128{0ULL, 0LL};
                } else {
                    uint64_t v = 0ULL;
                    if (ok) {
                        const uint64_t ur = static_cast<uint64_t>(r);
                        if (kc.fixed_width != 0u) {
                            if (kc.dtype == TENZZA_DTYPE_F32) v = tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(kc.data)[ur]);
                            else if (kc.dtype == TENZZA_DTYPE_F64) v = tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(kc.data)[ur]);
                            else if (tenzza::expr::IsSignedIntDType(static_cast<uint8_t>(kc.dtype))) v = static_cast<uint64_t>(LoadSignedI64(kc, ur));
                            else v = LoadUnsignedU64(kc, ur);
                        } else {
                            tenzza::expr::LoadScalar64FromCol(c.cols[ks.col_idx].col, ur, v, ok);
                        }
                    }
                    tenzza::expr::StoreScalar64ToCol(dst, ks.dtype, g, ok ? v : 0ULL);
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
    TENZZA_HJ_GSTRIDE(w, BitWords(ng)) {
        uint64_t m = 0ULL; U64 wb = 0ULL; bool hn = false;
        const uint64_t b = w << 6u, lim = (b + 64ULL < ng) ? (b + 64ULL) : ng;
        for (uint64_t g = b; g < lim; ++g) {
            const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
            if (rep_o && ki == 0u) rep_o[g] = static_cast<uint32_t>(rids[c.num_tables - 1u]);
            bool ok = false; uint32_t len = 0u;
            if (ks.is_expr) {
                uint64_t v = 0ULL; tenzza::expr::ExprStrSlice sl{};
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
    TENZZA_HJ_GSTRIDE(g, ng) {
        const int32_t *rids = c.greps + static_cast<size_t>(g) * kMaxTablesInChain;
        uint8_t *dst = chars + offs[g];
        if (ks.is_expr) {
            uint64_t v = 0ULL; tenzza::expr::ExprStrSlice sl{}; bool ok = false;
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



inline bool IsNoopWidenCast64(uint8_t src_dt, uint8_t dst_dt, uint8_t flags) {
    if ((flags & tenzza::expr::cast::kLogicalCast) != 0u) return false;
    if (src_dt == dst_dt) return src_dt != TENZZA_DTYPE_VARCHAR && src_dt != TENZZA_DTYPE_I128;
    if (tenzza::expr::IsSignedIntDType(src_dt) && tenzza::expr::IsSignedIntDType(dst_dt)) {
        return FixedWidth(dst_dt) >= FixedWidth(src_dt);
    }
    if (tenzza::expr::IsUnsignedIntDType(src_dt) && tenzza::expr::IsUnsignedIntDType(dst_dt)) {
        return FixedWidth(dst_dt) >= FixedWidth(src_dt);
    }
    if (tenzza::expr::IsUnsignedIntDType(src_dt) && tenzza::expr::IsSignedIntDType(dst_dt)) {
        return FixedWidth(dst_dt) > FixedWidth(src_dt);
    }
    return false;
}

inline void TryClassifyFastZeroMatExpr(const InlineExprBundle &b,
                                       const std::vector<TenzzaColumnView> &cflat,
                                       ZeroMatAggSpecDev &d) {
    const TenzzaExprProgramDesc &p = b.prog;
    if (b.meta.uses_varchar || b.meta.uses_int128 || p.output_dtype == TENZZA_DTYPE_VARCHAR ||
        p.output_dtype == TENZZA_DTYPE_I128 || p.num_instructions == 0u || p.num_instructions > 8u ||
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
        case TENZZA_EOP_COLUMN: {
            if (ins.src0_reg >= cflat.size()) return;
            const uint8_t cdt = static_cast<uint8_t>(cflat[ins.src0_reg].dtype);
            if (cdt == TENZZA_DTYPE_VARCHAR || cdt == TENZZA_DTYPE_I128) return;
            next.kind = kZmRegCol;
            next.col = ins.src0_reg;
            next.dt = cdt;
            break;
        }
        case TENZZA_EOP_CONSTANT: {
            uint64_t cv = 0ULL;
            bool cok = false;
            tenzza::expr::EvalConstScalar64(ins, cv, cok);
            next.kind = kZmRegConst;
            next.dt = ins.result_type;
            next.c1 = cv;
            next.v1 = cok ? 1u : 0u;
            break;
        }
        case TENZZA_EOP_REFERENCE: {
            if (ins.src0_reg >= 16u) return;
            next = regs[ins.src0_reg];
            break;
        }
        case TENZZA_EOP_CAST: {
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
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL: {
            if (ins.src0_reg >= 16u) return;
            const ZmRegState &src = regs[ins.src0_reg];
            if (src.kind != kZmRegCol) return;
            next.kind = kZmRegIsNull;
            next.col = src.col;
            next.dt = TENZZA_DTYPE_BOOL;
            next.negate = (ins.opcode == TENZZA_EOP_IS_NOT_NULL) ? 1u : 0u;
            break;
        }
        case TENZZA_EOP_COALESCE: {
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
        case TENZZA_EOP_CASE_WHEN: {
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

inline bool TryCompileSingleTableZeroMatTinyAlu(const TenzzaExprProgramDesc &prog,
                                                const std::vector<TenzzaColumnView> &cflat,
                                                const std::vector<uint8_t> &ctbl,
                                                int32_t device_id,
                                                std::vector<std::shared_ptr<void>> &pins,
                                                tenzza::expr::tiny::TinyAluProgV2 &out,
                                                uint8_t &tbl_out) {
    tbl_out = 0u;
    if (prog.num_instructions == 0u ||
        prog.num_instructions > tenzza::expr::tiny::kTinyV2MaxInstrs) {
        return false;
    }
    TenzzaExprProgramDesc remapped = prog;
    std::vector<TenzzaColumnView> local_cols;
    std::vector<uint32_t> orig_indices;
    int32_t found_tbl = -1;
    uint64_t tbl_rows = 0ULL;
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        auto &ins = remapped.instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        if (ins.src0_reg >= cflat.size()) return false;
        const int32_t t = static_cast<int32_t>(ctbl[ins.src0_reg]);
        if (found_tbl < 0) {
            found_tbl = t;
            tbl_rows = cflat[ins.src0_reg].row_count;
        } else if (found_tbl != t) {
            return false; // Multi-table expression uses general InlineExprBundle fallback
        }
        uint32_t mapped_idx = UINT32_MAX;
        for (uint32_t i = 0u; i < orig_indices.size(); ++i) {
            if (orig_indices[i] == ins.src0_reg) { mapped_idx = i; break; }
        }
        if (mapped_idx == UINT32_MAX) {
            if (local_cols.size() >= tenzza::expr::tiny::kTinyV2MaxInputs) return false;
            mapped_idx = static_cast<uint32_t>(local_cols.size());
            orig_indices.push_back(ins.src0_reg);
            local_cols.push_back(cflat[ins.src0_reg]);
        }
        ins.src0_reg = static_cast<uint8_t>(mapped_idx);
    }
    if (found_tbl < 0) {
        if (cflat.empty()) return false;
        found_tbl = 0;
        tbl_rows = cflat[0].row_count;
    }
    remapped.num_inputs = static_cast<uint8_t>(local_cols.size());
    bool used_comp = false;
    if (!tenzza::expr::tiny::TryCompileTinyAluProgV2(
            remapped, local_cols.empty() ? nullptr : local_cols.data(),
            static_cast<uint32_t>(local_cols.size()), tbl_rows, device_id, pins, out, used_comp)) {
        return false;
    }
    tbl_out = static_cast<uint8_t>(found_tbl);
    return true;
}

int32_t PrepareZeroMatHost(const TenzzaJoinPlanDesc *plan, TenzzaJoinResultDesc *res,
                           const std::vector<TenzzaColumnView> &cflat,
                           const std::vector<uint8_t> &ctbl, uint32_t ntables, OwnedTempPool &pool,
                           PreparedZeroMatHost &o) {
    o = {};
    if (!plan->enable_zero_mat_agg_sink) return TENZZA_JOIN_OK;
    const auto *ap = plan->chained_agg_plan_or_null; auto *ar = res->chained_agg_result_or_null;
    TENZZA_HJ_CHK(!ap || !ar || ap->num_keys > TENZZA_AGG_MAX_KEYS || ap->num_aggs == 0u ||
                ap->num_aggs > TENZZA_AGG_MAX_AGGS || !ap->aggs || !ar->out_agg_cols ||
                (ap->num_keys > 0u && !ap->keys), TENZZA_JOIN_ERR_INVALID_ARG);
    TENZZA_HJ_CHK(ap->num_keys > 0u && ar->capacity_groups == 0ULL, TENZZA_JOIN_ERR_BUFFER_TOO_SMALL);
    o.enabled = true; o.num_tables = ntables; o.nk = ap->num_keys; o.na = ap->num_aggs;
    o.gfmask = ap->d_global_filter_bitmask_or_null;
    o.gcap = o.nk ? std::max<uint64_t>(1ULL, ar->capacity_groups) : 1ULL;
    o.ht_cap = o.nk ? NextPow2(std::max<uint64_t>(128ULL, o.gcap * 2ULL)) : 1ULL;
    o.keys.resize(o.nk); o.rkcols.resize(o.nk); o.rktbl.assign(o.nk, 0u);
    o.kexpr_idx.assign(o.nk, -1); o.k_tiny_idx.assign(o.nk, -1);

    for (uint32_t k = 0u; k < o.nk; ++k) {
        const auto &ks = ap->keys[k];
        TENZZA_HJ_CHK(ks.collation_is_non_binary != 0u, TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
        o.keys[k] = {};
        if (ks.is_expr) {
            TENZZA_HJ_CHK(!ks.expr_program_or_null, TENZZA_JOIN_ERR_INVALID_ARG);
            InlineExprBundle b{}; b.prog = *ks.expr_program_or_null;
            const int32_t rc = ValidateMultiTableExpr(ks.expr_program_or_null, cflat, -1, b.meta);
            if (rc != TENZZA_JOIN_OK) return rc;
            o.keys[k].is_expr = 1u; o.keys[k].dtype = b.prog.output_dtype;
            o.kexpr_idx[k] = static_cast<int32_t>(o.kexprs.size()); o.kexprs.push_back(b);
            tenzza::expr::tiny::TinyAluProgV2 tp{};
            uint8_t ttbl = 0u;
            if (TryCompileSingleTableZeroMatTinyAlu(*ks.expr_program_or_null, cflat, ctbl,
                                                    pool.device, pool.fixed_pins, tp, ttbl)) {
                o.keys[k].tiny_tbl_idx = ttbl;
                o.k_tiny_idx[k] = static_cast<int32_t>(o.tiny_kexprs.size());
                o.tiny_kexprs.push_back(tp);
            }
        } else {
            TENZZA_HJ_CHK(ks.col_idx >= cflat.size(), TENZZA_JOIN_ERR_INVALID_ARG);
            const int32_t rc = BuildJoinKeyColumnDev(cflat[ks.col_idx], cflat[ks.col_idx].row_count, 1u, pool, o.rkcols[k]);
            if (rc != TENZZA_JOIN_OK) return rc;
            o.rktbl[k] = ctbl[ks.col_idx]; o.keys[k].col_idx = ks.col_idx;
            o.keys[k].dtype = static_cast<uint8_t>(cflat[ks.col_idx].dtype);
        }
        TENZZA_HJ_CHK(ar->out_key_cols && ar->out_key_cols[k].dtype != static_cast<int32_t>(o.keys[k].dtype), TENZZA_JOIN_ERR_INVALID_ARG);
    }
    o.use_short_str_key0 =
        (o.nk == 1u && o.keys[0].is_expr == 0u && o.keys[0].dtype == TENZZA_DTYPE_VARCHAR);

    o.aggs.resize(o.na); o.aexpr_idx.assign(o.na, -1); o.a_tiny_idx.assign(o.na, -1);
    for (uint32_t a = 0u; a < o.na; ++a) {
        const auto &as = ap->aggs[a];
        TENZZA_HJ_CHK(as.collation_is_non_binary != 0u, TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
        TENZZA_HJ_CHK(as.val_transform != TENZZA_AGG_VAL_IDENTITY, TENZZA_JOIN_ERR_UNSUPPORTED);
        TENZZA_HJ_CHK(as.agg_op < TENZZA_AGG_OP_COUNT_STAR || as.agg_op > TENZZA_AGG_OP_MAX, TENZZA_JOIN_ERR_UNSUPPORTED);
        const int32_t out_dt = ar->out_agg_cols[a].dtype;
        ZeroMatAggSpecDev d{};
        d.agg_op = as.agg_op;
        d.out_dt = static_cast<uint8_t>(out_dt);
        d.has_fmask = as.has_filter_mask ? uint8_t(1u) : uint8_t(0u);
        d.fmask = as.d_filter_bitmask_or_null;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (as.has_expr_input) {
                TENZZA_HJ_CHK(!as.expr_input_or_null, TENZZA_JOIN_ERR_INVALID_ARG);
                InlineExprBundle b{}; b.prog = *as.expr_input_or_null;
                const int32_t rc = ValidateMultiTableExpr(as.expr_input_or_null, cflat, -1, b.meta);
                if (rc != TENZZA_JOIN_OK) return rc;
                d.has_expr = 1u; d.in_dt = b.prog.output_dtype;
                TryClassifyFastZeroMatExpr(b, cflat, d);
                o.aexpr_idx[a] = static_cast<int32_t>(o.aexprs.size()); o.aexprs.push_back(b);
                if (d.fast_expr_kind == kZmFastExprNone) {
                    tenzza::expr::tiny::TinyAluProgV2 tp{};
                    uint8_t ttbl = 0u;
                    if (TryCompileSingleTableZeroMatTinyAlu(*as.expr_input_or_null, cflat, ctbl,
                                                            pool.device, pool.fixed_pins, tp, ttbl)) {
                        d.tiny_tbl_idx = ttbl;
                        o.a_tiny_idx[a] = static_cast<int32_t>(o.tiny_aexprs.size());
                        o.tiny_aexprs.push_back(tp);
                    }
                }
            } else {
                TENZZA_HJ_CHK(as.value_col_idx >= cflat.size(), TENZZA_JOIN_ERR_INVALID_ARG);
                d.col_idx = as.value_col_idx; d.in_dt = static_cast<uint8_t>(cflat[as.value_col_idx].dtype);
            }
            TENZZA_HJ_CHK(((as.agg_op >= TENZZA_AGG_OP_SUM_I128) && (d.in_dt == TENZZA_DTYPE_VARCHAR || d.in_dt == TENZZA_DTYPE_I128)) ||
                        (as.agg_op == TENZZA_AGG_OP_SUM_I128 && (d.in_dt == TENZZA_DTYPE_F32 || d.in_dt == TENZZA_DTYPE_F64)),
                        TENZZA_JOIN_ERR_UNSUPPORTED);
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.agg_op == TENZZA_AGG_OP_COUNT) {
            TENZZA_HJ_CHK(out_dt != TENZZA_DTYPE_I64 && out_dt != TENZZA_DTYPE_U64, TENZZA_JOIN_ERR_INVALID_ARG);
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            TENZZA_HJ_CHK(out_dt != TENZZA_DTYPE_I128 && out_dt != TENZZA_DTYPE_I64, TENZZA_JOIN_ERR_UNSUPPORTED);
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            TENZZA_HJ_CHK(out_dt != TENZZA_DTYPE_F64 && out_dt != TENZZA_DTYPE_F32, TENZZA_JOIN_ERR_UNSUPPORTED);
        } else {
            TENZZA_HJ_CHK(out_dt != static_cast<int32_t>(d.in_dt), TENZZA_JOIN_ERR_INVALID_ARG);
        }
        o.aggs[a] = d;
    }
    return TENZZA_JOIN_OK;
}

bool AddZeroMatScratch(const PreparedZeroMatHost &z, size_t &need) {
    if (!z.enabled) return true;
    size_t sb = 0u;
    (void)tenzza::runtime::prim::ExclusiveSum(nullptr, sb, static_cast<const uint32_t *>(nullptr),
                                      static_cast<uint32_t *>(nullptr), static_cast<size_t>(z.gcap) + 1u, nullptr);
    return AddAligned(need, z.nk, sizeof(ZeroMatKeySpecDev)) && AddAligned(need, z.nk, sizeof(JoinKeyColumnDevice)) &&
           AddAligned(need, z.nk, 1u) && AddAligned(need, z.kexprs.size(), sizeof(InlineExprBundle)) &&
           AddAligned(need, z.tiny_kexprs.size(), sizeof(tenzza::expr::tiny::TinyAluProgV2)) &&
           AddAligned(need, z.na, sizeof(ZeroMatAggSpecDev)) && AddAligned(need, z.aexprs.size(), sizeof(InlineExprBundle)) &&
           AddAligned(need, z.tiny_aexprs.size(), sizeof(tenzza::expr::tiny::TinyAluProgV2)) &&
           AddAligned(need, z.ht_cap, sizeof(ZeroMatGroupSlot)) &&
           AddAligned(need, z.use_short_str_key0 ? z.ht_cap : 0ULL, sizeof(uint64_t)) &&
           AddAligned(need, z.gcap * kMaxTablesInChain, sizeof(int32_t)) &&
           AddAligned(need, z.gcap * z.na, sizeof(ZeroMatAggSlot)) && AddAligned(need, 4u, sizeof(uint32_t)) &&
           AddAligned(need, z.gcap + 1ULL, sizeof(uint32_t)) && AddAligned(need, std::max<size_t>(4096u, sb), 1u);
}

int32_t SetupZeroMatDevice(PreparedZeroMatHost &z, const MultiTableColDev *d_cols, uint32_t *d_ovf,
                           BumpAlloc &ba, hipStream_t st, ZeroMatAggCtxDev &c) {
    std::memset(&c, 0, sizeof(c));
    if (!z.enabled) return TENZZA_JOIN_OK;
    auto *dk = z.kexprs.empty() ? nullptr : ba.Alloc<InlineExprBundle>(z.kexprs.size());
    auto *dtk = z.tiny_kexprs.empty() ? nullptr : ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(z.tiny_kexprs.size());
    auto *da = z.aexprs.empty() ? nullptr : ba.Alloc<InlineExprBundle>(z.aexprs.size());
    auto *dta = z.tiny_aexprs.empty() ? nullptr : ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(z.tiny_aexprs.size());
    auto *dkeys = z.nk ? ba.Alloc<ZeroMatKeySpecDev>(z.nk) : nullptr;
    auto *drk = z.nk ? ba.Alloc<JoinKeyColumnDevice>(z.nk) : nullptr;
    auto *drt = z.nk ? ba.Alloc<uint8_t>(z.nk) : nullptr;
    auto *daggs = ba.Alloc<ZeroMatAggSpecDev>(z.na);
    auto *dgsl = z.nk ? ba.Alloc<ZeroMatGroupSlot>(z.ht_cap) : nullptr;
    auto *dgk1 = (z.nk && z.use_short_str_key0) ? ba.Alloc<uint64_t>(z.ht_cap) : nullptr;
    auto *dgrp = z.nk ? ba.Alloc<int32_t>(z.gcap * kMaxTablesInChain) : nullptr;
    auto *dst = ba.Alloc<ZeroMatAggSlot>(z.gcap * z.na);
    auto *dctrl = ba.Alloc<uint32_t>(4u);
    TENZZA_HJ_CHK(!daggs || !dst || !dctrl || (!z.kexprs.empty() && !dk) || (!z.aexprs.empty() && !da) ||
                (!z.tiny_kexprs.empty() && !dtk) || (!z.tiny_aexprs.empty() && !dta) ||
                (z.nk && (!dkeys || !drk || !drt || !dgsl || !dgrp || (z.use_short_str_key0 && !dgk1))),
                TENZZA_JOIN_ERR_DEVICE_ALLOC);
    for (uint32_t k = 0u; k < z.nk; ++k) {
        if (z.kexpr_idx[k] >= 0) z.keys[k].expr = dk + z.kexpr_idx[k];
        if (z.k_tiny_idx[k] >= 0) z.keys[k].tiny_expr = dtk + z.k_tiny_idx[k];
    }
    for (uint32_t a = 0u; a < z.na; ++a) {
        if (z.aexpr_idx[a] >= 0) z.aggs[a].expr = da + z.aexpr_idx[a];
        if (z.a_tiny_idx[a] >= 0) z.aggs[a].tiny_expr = dta + z.a_tiny_idx[a];
    }
    TENZZA_HJ_CHK(!H2DAsync(dk, z.kexprs.data(), z.kexprs.size(), st) ||
                !H2DAsync(dtk, z.tiny_kexprs.data(), z.tiny_kexprs.size(), st) ||
                !H2DAsync(da, z.aexprs.data(), z.aexprs.size(), st) ||
                !H2DAsync(dta, z.tiny_aexprs.data(), z.tiny_aexprs.size(), st) ||
                !H2DAsync(dkeys, z.keys.data(), z.nk, st) || !H2DAsync(drk, z.rkcols.data(), z.nk, st) ||
                !H2DAsync(drt, z.rktbl.data(), z.nk, st) || (z.nk && !ZeroAsync(dgsl, z.ht_cap, st)) ||
                (dgk1 && !ZeroAsync(dgk1, z.ht_cap, st)) ||
                !H2DAsync(daggs, z.aggs.data(), z.na, st) || !ZeroAsync(dctrl, 4u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    InitZeroMatStatesKernel<<<GridFor(z.gcap * z.na), kBlockThreads, 0, st>>>(dst, z.gcap, daggs, z.na);
    TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    c = {z.num_tables, z.nk, z.na, z.gcap, z.ht_cap - 1ULL, d_cols, drk, drt, dkeys, daggs,
         z.gfmask, dgsl, dgrp, dst, dctrl, dctrl + 1u, d_ovf, dgk1,
         z.use_short_str_key0 ? uint8_t(1u) : uint8_t(0u), {0u}};
    return TENZZA_JOIN_OK;
}

int32_t FinalizeZeroMatHost(const PreparedZeroMatHost &z, const ZeroMatAggCtxDev &c,
                            TenzzaAggResultDesc *ar, BumpAlloc &ba, hipStream_t st) {
    if (!z.enabled) return TENZZA_JOIN_OK;
    uint32_t hc[2]{0u, 0u};
    TENZZA_HJ_CHK(HipFail(hipMemcpyAsync(hc, c.num_groups, sizeof(hc), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (hc[1] != 0u || (z.nk > 0u && hc[0] > z.gcap)) { ar->out_num_groups = hc[0]; return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL; }
    const uint64_t ng = z.nk ? static_cast<uint64_t>(hc[0]) : 1ULL;
    ar->out_num_groups = ng;
    ar->executed_variant = z.nk ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH : TENZZA_AGG_VARIANT_A0_TREE_RLE;
    ar->spill_triggered = 0u; ar->partitions_processed = 1u;
    if (ng == 0ULL) {
        if (ar->out_key_cols) {
            bool need_sync = false;
            for (uint32_t k = 0u; k < z.nk; ++k) {
                auto &okc = ar->out_key_cols[k];
                okc.row_count = 0ULL;
                okc.has_nulls = 0u;
                if (okc.dtype == TENZZA_DTYPE_VARCHAR) {
                    okc.byte_count = 0ULL;
                    if (okc.d_offs != nullptr) {
                        TENZZA_HJ_CHK(!ZeroAsync(okc.d_offs, 1u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                        need_sync = true;
                    }
                }
            }
            if (need_sync) {
                TENZZA_HJ_CHK(HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            }
        }
        for (uint32_t a = 0u; a < z.na; ++a) { ar->out_agg_cols[a].row_count = 0ULL; ar->out_agg_cols[a].has_nulls = 0u; }
        return TENZZA_JOIN_OK;
    }

    uint32_t *d_any = c.num_groups + 2u;
    auto *d_stot = ba.Alloc<U64>(1u); auto *d_slen = ba.Alloc<uint32_t>(ng + 1ULL);
    size_t scan_tb = 0u;
    (void)tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tb, d_slen, d_slen, static_cast<size_t>(ng) + 1u, st);
    void *d_stmp = ba.AllocBytes(std::max<size_t>(256u, scan_tb));
    TENZZA_HJ_CHK(!d_stot || !d_slen || !d_stmp, TENZZA_JOIN_ERR_DEVICE_ALLOC);

    if (ar->out_key_cols) {
        for (uint32_t k = 0u; k < z.nk; ++k) {
            auto &okc = ar->out_key_cols[k]; uint32_t hn = 0u;
            TENZZA_HJ_CHK(!ZeroAsync(d_any, 1u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            if (okc.dtype == TENZZA_DTYPE_VARCHAR) {
                TENZZA_HJ_CHK(!okc.d_offs, TENZZA_JOIN_ERR_INVALID_ARG);
                TENZZA_HJ_CHK(!ZeroAsync(d_stot, 1u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                FinalizeZeroMatStrKeyPass1Kernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
                    c, ng, k, d_slen, okc.d_valid_bits, d_any, d_stot, ar->d_rep_row_ids_out);
                U64 htot = 0ULL;
                TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&htot, d_stot, sizeof(htot), hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) || HipFail(hipStreamSynchronize(st)),
                            TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                if (htot > 0ULL && ((okc.byte_count > 0ULL && htot > okc.byte_count) ||
                                    (okc.byte_count == 0ULL && !okc.d_data))) {
                    okc.byte_count = htot;
                    return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                }
                TENZZA_HJ_CHK(htot > 0ULL && !okc.d_data, TENZZA_JOIN_ERR_INVALID_ARG);
                size_t tb = scan_tb;
                TENZZA_HJ_CHK(HipFail(tenzza::runtime::prim::ExclusiveSum(d_stmp, tb, d_slen, okc.d_offs, static_cast<size_t>(ng) + 1u, st)) ||
                            (okc.d_lens && HipFail(hipMemcpyAsync(okc.d_lens, d_slen, ng * sizeof(uint32_t), hipMemcpyDeviceToDevice, st))),
                            TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                if (htot) FinalizeZeroMatStrKeyPass2Kernel<<<GridFor(ng), kBlockThreads, 0, st>>>(c, ng, k, okc.d_offs, static_cast<uint8_t *>(okc.d_data));
                TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                okc.byte_count = htot;
            } else {
                TENZZA_HJ_CHK(!okc.d_data, TENZZA_JOIN_ERR_INVALID_ARG);
                FinalizeZeroMatFixedKeyKernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
                    c, ng, k, okc.d_data, okc.d_valid_bits, d_any, ar->d_rep_row_ids_out);
                TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            }
            okc.row_count = ng; okc.has_nulls = hn ? 1u : 0u;
        }
    } else if (ar->d_rep_row_ids_out != nullptr && z.nk > 0u) {
        FinalizeZeroMatRepRowsKernel<<<GridFor(ng), kBlockThreads, 0, st>>>(
            c.greps, c.num_tables, ng, ar->d_rep_row_ids_out);
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }
    for (uint32_t a = 0u; a < z.na; ++a) {
        auto &oac = ar->out_agg_cols[a]; uint32_t hn = 0u;
        TENZZA_HJ_CHK(!oac.d_data, TENZZA_JOIN_ERR_INVALID_ARG);
        TENZZA_HJ_CHK(!ZeroAsync(d_any, 1u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        FinalizeZeroMatAggColKernel<<<GridFor(BitWords(ng)), kBlockThreads, 0, st>>>(
            c.states, ng, z.na, a, z.aggs[a].agg_op, z.aggs[a].in_dt, z.aggs[a].out_dt, oac.d_data, oac.d_valid_bits, d_any);
        TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(&hn, d_any, sizeof(hn), hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        oac.row_count = ng; oac.has_nulls = hn ? 1u : 0u;
    }
    return TENZZA_JOIN_OK;
}
