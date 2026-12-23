// SPDX-License-Identifier: Apache-2.0
// F2 inline E3 fused A4 hash aggregation and A2 -> A4 zero-rescan mid-scan spill merger.

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {

struct WelfordMergeOp {
    __host__ __device__ inline WelfordState operator()(const WelfordState &a,
                                                       const WelfordState &b) const {
        return WelfordMerge(a, b);
    }
};

namespace {

// ---------------------------------------------------------------------------
// F2 Inline E3 Filter/Key/Agg-Input Fused A4 Kernels (Zero Temp Materialization)
// ---------------------------------------------------------------------------

struct FilterProgSmem {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    tenzza::expr::ExprDeviceCol inputs[tenzza::expr::inlined::kInlineMaxInputs];
};

struct EmptyFilterSmem {
    uint32_t unused;
};


__device__ inline uint64_t LoadInlineFixed64KeyCols(const GaggDeviceCol &c0,
                                                    const GaggDeviceCol &c1, uint32_t r,
                                                    bool is_pair32) {
    if (is_pair32) {
        const uint64_t a = EncodeTotalOrderKey64Fixed(c0, r) & 0xFFFFFFFFULL;
        const uint64_t b = EncodeTotalOrderKey64Fixed(c1, r) & 0xFFFFFFFFULL;
        return (a << 32u) | b;
    }
    return EncodeTotalOrderKey64Fixed(c0, r);
}

template <bool kInlineFilter, bool kInlineAggExpr, uint32_t kCombSlots>
__launch_bounds__(256)
__global__ void A4InsertInline64MultiAggFusedKernel(
    GaggDeviceCol key0, GaggDeviceCol key1, GaggAggSet aggs,
    const GaggInlineAggExprSet *d_inline_exprs, uint8_t is_pair32, uint8_t allow_null_key,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t comb_pool_words, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow,
    uint32_t *d_overflow) {
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmem, EmptyFilterSmem> s_filt;
    if constexpr (kInlineFilter) {
        tenzza::expr::inlined::LoadInlineProgramToShared(d_inline_exprs->filter_prog, s_filt.prog,
                                                    s_filt.meta, s_filt.inputs);
    }
    const uint32_t inline_key_mask = kInlineAggExpr ? d_inline_exprs->inline_key_mask : 0u;
    const uint32_t inline_agg_mask = kInlineAggExpr ? d_inline_exprs->inline_agg_mask : 0u;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const bool comb_on =
        (FusedMultiCombSetupDyn<kCombSlots>(aggs, s_comb_slot, s_comb_pool, comb_pool_words,
                                            s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool fast_cmp_filter = false;
    uint8_t fc_col_idx = 0u;
    uint8_t fc_cmp_op = 0u;
    uint8_t fc_cmp_dt = 0u;
    bool fc_swapped = false;
    uint64_t fc_cval = 0ULL;
    if constexpr (kInlineFilter) {
        const uint16_t ni = s_filt.prog.num_instructions;
        if (ni == 3u || ni == 4u) {
            const auto &ins_cmp = s_filt.prog.instructions[ni - 1u];
            const uint8_t op = ins_cmp.opcode;
            const bool is_cmp = (op == TENZZA_EOP_EQUAL || op == TENZZA_EOP_NOT_EQUAL ||
                                 op == TENZZA_EOP_LESS_THAN || op == TENZZA_EOP_LESS_THAN_OR_EQUAL ||
                                 op == TENZZA_EOP_GREATER_THAN ||
                                 op == TENZZA_EOP_GREATER_THAN_OR_EQUAL);
            const uint8_t cdt = s_filt.meta.src0_dtype[ni - 1u];
            if (is_cmp && ins_cmp.dst_reg == s_filt.prog.output_reg &&
                tenzza::expr::IsIntegerDType(cdt)) {
                auto int_rank = [](uint8_t dt) -> uint8_t {
                    switch (dt) {
                    case TENZZA_DTYPE_I8:  case TENZZA_DTYPE_U8:  return 1u;
                    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
                    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: return 4u;
                    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: return 8u;
                    default: return 0u;
                    }
                };
                auto is_widening_noop = [&](uint8_t src_dt, uint8_t dst_dt) -> bool {
                    const uint8_t sr = int_rank(src_dt);
                    const uint8_t dr = int_rank(dst_dt);
                    if (sr == 0u || dr == 0u) return false;
                    if (tenzza::expr::IsSignedIntDType(src_dt) && tenzza::expr::IsSignedIntDType(dst_dt))
                        return dr >= sr;
                    if (tenzza::expr::IsUnsignedIntDType(src_dt) && tenzza::expr::IsUnsignedIntDType(dst_dt))
                        return dr >= sr;
                    if (tenzza::expr::IsUnsignedIntDType(src_dt) && tenzza::expr::IsSignedIntDType(dst_dt))
                        return dr > sr;
                    return false;
                };
                int col_reg = -1;
                int const_reg = -1;
                uint8_t col_in = 0u;
                uint64_t cv = 0ULL;
                bool cv_ok = false;
                bool ok = true;
                for (uint16_t pc = 0u; pc + 1u < ni; ++pc) {
                    const auto &ins = s_filt.prog.instructions[pc];
                    if (ins.opcode == TENZZA_EOP_COLUMN && col_reg < 0) {
                        col_reg = ins.dst_reg;
                        col_in = ins.src0_reg;
                    } else if (ins.opcode == TENZZA_EOP_CONSTANT && const_reg < 0) {
                        tenzza::expr::EvalConstScalar64(ins, cv, cv_ok);
                        if (!cv_ok) { ok = false; break; }
                        const_reg = ins.dst_reg;
                    } else if (ins.opcode == TENZZA_EOP_CAST && col_reg >= 0 &&
                               ins.src0_reg == static_cast<uint8_t>(col_reg) &&
                               is_widening_noop(s_filt.meta.src0_dtype[pc], ins.result_type)) {
                        col_reg = ins.dst_reg;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (ok && col_reg >= 0 && const_reg >= 0) {
                    if (ins_cmp.src0_reg == static_cast<uint8_t>(col_reg) &&
                        ins_cmp.src1_reg == static_cast<uint8_t>(const_reg)) {
                        fast_cmp_filter = true;
                        fc_col_idx = col_in;
                        fc_cmp_op = op;
                        fc_cmp_dt = cdt;
                        fc_swapped = false;
                        fc_cval = cv;
                    } else if (ins_cmp.src1_reg == static_cast<uint8_t>(col_reg) &&
                               ins_cmp.src0_reg == static_cast<uint8_t>(const_reg)) {
                        fast_cmp_filter = true;
                        fc_col_idx = col_in;
                        fc_cmp_op = op;
                        fc_cmp_dt = cdt;
                        fc_swapped = true;
                        fc_cval = cv;
                    }
                }
            }
        }
    }

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const uint32_t null_slot = static_cast<uint32_t>(cap + 1ULL);
    int32_t eff_dt0 = key0.dtype;
    if constexpr (kInlineAggExpr) {
        if ((inline_key_mask & 1u) != 0u) {
            eff_dt0 = static_cast<int32_t>(d_inline_exprs->key_progs[0].output_dtype);
        }
    }
    const bool track_min_rep =
        IsFloatKeyDType(eff_dt0) || (is_pair32 != 0u && IsFloatKeyDType(key1.dtype));
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
              *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        if constexpr (kInlineFilter) {
            if (fast_cmp_filter) {
                uint64_t fval = 0ULL;
                bool fv = false;
                tenzza::expr::LoadScalar64FromCol(s_filt.inputs[fc_col_idx], r, fval, fv);
                const bool pass =
                    fv && (fc_swapped
                               ? tenzza::expr::EvalCompare64(fc_cmp_op, fc_cmp_dt, fc_cval, fval)
                               : tenzza::expr::EvalCompare64(fc_cmp_op, fc_cmp_dt, fval, fc_cval));
                if (!pass) {
                    if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
                    continue;
                }
            } else {
                const auto fres = tenzza::expr::inlined::EvalFixedExprRow64Call(
                    &s_filt.prog, &s_filt.meta, s_filt.inputs, r);
                if (fres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (fres.valid == 0u || fres.val == 0ULL) {
                    if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
                    continue;
                }
            }
        }

        uint64_t key = 0ULL;
        bool key_is_null = false;
        if constexpr (kInlineAggExpr) {
            if ((inline_key_mask & 1u) != 0u) {
                const auto &kref = d_inline_exprs->key_progs[0];
                const auto kres = tenzza::expr::inlined::EvalFixedExprRow64Call(
                    kref.d_prog, kref.d_meta, kref.d_inputs, r);
                if (kres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (kres.valid == 0u) {
                    key_is_null = true;
                } else {
                    key = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(kref.output_dtype,
                                                                              kres.val);
                }
            } else if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = LoadInlineFixed64KeyCols(key0, key1, r, is_pair32 != 0u);
            }
        } else {
            if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = LoadInlineFixed64KeyCols(key0, key1, r, is_pair32 != 0u);
            }
        }

        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[prev_slot], r);
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle<kCombSlots>(aggs, slot_soa, rp, s_comb_slot,
                                                         s_comb_pool, s_agg_off, comb_on, prev_slot,
                                                         prev_cstar_run, s0);
            }
            if (key_is_null) {
                if (track_min_rep) {
                    AtomicMinInlineRep(&d_inline_rep[null_slot], r);
                } else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                           kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
            } else if (key == kEmptyInlineKey) {
                if (track_min_rep) {
                    AtomicMinInlineRep(&d_inline_rep[sentinel_slot], r);
                } else if (*reinterpret_cast<const volatile uint32_t *>(
                               &d_inline_rep[sentinel_slot]) == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            else d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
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

        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<0, kCombSlots>(aggs, slot_soa, rp.direct_mask,
                                                         s_comb_slot, s_comb_pool, s_agg_off,
                                                         comb_on, matched, r);
        }
        if constexpr (kInlineAggExpr) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    comb_on ? FusedMultiCombLookup<kCombSlots>(s_comb_slot, matched) : kCombSlots;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const auto &aref = d_inline_exprs->agg_progs[a];
                    const auto ares = tenzza::expr::inlined::EvalFixedExprRow64Call(
                        aref.d_prog, aref.d_meta, aref.d_inputs, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        FusedMultiCombAccumInlineScalar<kCombSlots>(
                            aggs.aggs[a], slot_soa.ptrs[a], aref.output_dtype, ares.val, cs,
                            s_comb_pool, s_agg_off[a], matched, r);
                    }
                }
                if (agg_ovf) {
                    aborted = true;
                    break;
                }
            }
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle<kCombSlots>(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                                 s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa<kCombSlots>(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off,
                                         comb_on, d_need_grow);
}

template <bool kInlineAggExpr>
__device__ inline bool EvalKey128Fused(const GaggDeviceCol &key0, const GaggDeviceCol &key1,
                                       const GaggInlineAggExprSet *d_inline_exprs,
                                       uint32_t inline_key_mask, uint32_t r, uint64_t &k0_out,
                                       uint64_t &k1_out, uint32_t &nm_out, bool &ovf_out) {
    bool n0 = false;
    bool n1 = false;
    if constexpr (kInlineAggExpr) {
        if ((inline_key_mask & 1u) != 0u) {
            const auto &kr0 = d_inline_exprs->key_progs[0];
            const auto r0 =
                tenzza::expr::inlined::EvalFixedExprRow64Call(kr0.d_prog, kr0.d_meta, kr0.d_inputs, r);
            if (r0.overflow != 0u) {
                ovf_out = true;
                return false;
            }
            if (r0.valid == 0u) {
                n0 = true;
                k0_out = 0ULL;
            } else {
                k0_out = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(kr0.output_dtype,
                                                                             r0.val);
            }
        } else if (!ColRowValidFixed(key0, r)) {
            n0 = true;
            k0_out = 0ULL;
        } else {
            k0_out = EncodeTotalOrderKey64Fixed(key0, r);
        }
        if ((inline_key_mask & 2u) != 0u) {
            const auto &kr1 = d_inline_exprs->key_progs[1];
            const auto r1 =
                tenzza::expr::inlined::EvalFixedExprRow64Call(kr1.d_prog, kr1.d_meta, kr1.d_inputs, r);
            if (r1.overflow != 0u) {
                ovf_out = true;
                return false;
            }
            if (r1.valid == 0u) {
                n1 = true;
                k1_out = 0ULL;
            } else {
                k1_out = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(kr1.output_dtype,
                                                                             r1.val);
            }
        } else if (!ColRowValidFixed(key1, r)) {
            n1 = true;
            k1_out = 0ULL;
        } else {
            k1_out = EncodeTotalOrderKey64Fixed(key1, r);
        }
    } else {
        if (!ColRowValidFixed(key0, r)) {
            n0 = true;
            k0_out = 0ULL;
        } else {
            k0_out = EncodeTotalOrderKey64Fixed(key0, r);
        }
        if (!ColRowValidFixed(key1, r)) {
            n1 = true;
            k1_out = 0ULL;
        } else {
            k1_out = EncodeTotalOrderKey64Fixed(key1, r);
        }
    }
    nm_out = (n0 ? 1u : 0u) | (n1 ? 2u : 0u);
    return true;
}

template <bool kInlineFilter, bool kInlineAggExpr, uint32_t kCombSlots>
__launch_bounds__(256)
__global__ void A4InsertInline128MultiAggFusedKernel(
    GaggDeviceCol key0, GaggDeviceCol key1, GaggAggSet aggs,
    const GaggInlineAggExprSet *d_inline_exprs, const uint32_t *d_row_ids_or_null,
    uint64_t num_rows, uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1, AggSoaSet slot_soa,
    uint64_t cap_mask, uint64_t max_probe, uint32_t comb_pool_words, uint32_t *d_row_slots_or_null,
    uint32_t *d_need_grow, uint32_t *d_overflow) {
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmem, EmptyFilterSmem> s_filt;
    if constexpr (kInlineFilter) {
        tenzza::expr::inlined::LoadInlineProgramToShared(d_inline_exprs->filter_prog, s_filt.prog,
                                                    s_filt.meta, s_filt.inputs);
    }
    const uint32_t inline_key_mask = kInlineAggExpr ? d_inline_exprs->inline_key_mask : 0u;
    const uint32_t inline_agg_mask = kInlineAggExpr ? d_inline_exprs->inline_agg_mask : 0u;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const bool comb_on =
        (FusedMultiCombSetupDyn<kCombSlots>(aggs, s_comb_slot, s_comb_pool, comb_pool_words,
                                            s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    int32_t eff_dt0 = key0.dtype;
    int32_t eff_dt1 = key1.dtype;
    if constexpr (kInlineAggExpr) {
        if ((inline_key_mask & 1u) != 0u) {
            eff_dt0 = static_cast<int32_t>(d_inline_exprs->key_progs[0].output_dtype);
        }
        if ((inline_key_mask & 2u) != 0u) {
            eff_dt1 = static_cast<int32_t>(d_inline_exprs->key_progs[1].output_dtype);
        }
    }
    const bool track_min_rep = IsFloatKeyDType(eff_dt0) || IsFloatKeyDType(eff_dt1);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_nm = 0u;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
              *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        if constexpr (kInlineFilter) {
            const auto fres = tenzza::expr::inlined::EvalFixedExprRow64Call(
                &s_filt.prog, &s_filt.meta, s_filt.inputs, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) {
                if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
                continue;
            }
        }

        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        uint32_t nm = 0u;
        bool kovf = false;
        if (!EvalKey128Fused<kInlineAggExpr>(key0, key1, d_inline_exprs, inline_key_mask, r, k0, k1,
                                             nm, kovf)) {
            if (kovf) atomicOr(d_overflow, 1u);
            aborted = true;
            break;
        }

        uint32_t matched = kEmptyRowId;
        if (has_prev && nm == prev_nm && k0 == prev_k0 && k1 == prev_k1) {
            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[prev_slot], r);
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle<kCombSlots>(aggs, slot_soa, rp, s_comb_slot,
                                                         s_comb_pool, s_agg_off, comb_on, prev_slot,
                                                         prev_cstar_run, s0);
            }
            uint64_t h64 = CombineHash64(
                0x243F6A8885A308D3ULL,
                ((nm & 1u) != 0u) ? 0xD1B54A32D192ED03ULL : SplitMix64(k0));
            h64 = CombineHash64(
                h64, ((nm & 2u) != 0u) ? 0xD1B54A32D192ED02ULL : SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 =
                (nm << 29u) | (static_cast<uint32_t>(h64 >> 35u) & 0x1FFFFFFFu);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            const uint64_t desired_ready = desired_pending | (1ULL << 32u);

            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        if (track_min_rep) {
                            PublishInline128ReadyPreserveMinRow(&d_entries[sl], desired_pending);
                        } else {
                            AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        }
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], r);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        uint32_t cnm = 0u;
                        bool dummy_ovf = false;
                        if (EvalKey128Fused<kInlineAggExpr>(key0, key1, d_inline_exprs,
                                                            inline_key_mask, crow, ck0, ck1, cnm,
                                                            dummy_ovf) &&
                            cnm == nm && ck0 == k0 && ck1 == k1) {
                            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], r);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_nm = nm;
            prev_slot = matched;
        }

        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<0, kCombSlots>(aggs, slot_soa, rp.direct_mask,
                                                         s_comb_slot, s_comb_pool, s_agg_off,
                                                         comb_on, matched, r);
        }
        if constexpr (kInlineAggExpr) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    comb_on ? FusedMultiCombLookup<kCombSlots>(s_comb_slot, matched) : kCombSlots;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const auto &aref = d_inline_exprs->agg_progs[a];
                    const auto ares = tenzza::expr::inlined::EvalFixedExprRow64Call(
                        aref.d_prog, aref.d_meta, aref.d_inputs, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        FusedMultiCombAccumInlineScalar<kCombSlots>(
                            aggs.aggs[a], slot_soa.ptrs[a], aref.output_dtype, ares.val, cs,
                            s_comb_pool, s_agg_off[a], matched, r);
                    }
                }
                if (agg_ovf) {
                    aborted = true;
                    break;
                }
            }
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle<kCombSlots>(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                                 s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa<kCombSlots>(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off,
                                         comb_on, d_need_grow);
}

__launch_bounds__(256)

// ---------------------------------------------------------------------------
// A2 -> A4 Zero-Rescan Mid-Scan Spill Kernels
// ---------------------------------------------------------------------------

__global__ void SpillInsertFlushedKernel(GaggKeySet keys, const FlushedSmemKey *d_flushed,
                                         uint64_t num_flushed, uint64_t *d_entries,
                                         uint64_t cap_mask, uint64_t max_probe,
                                         uint32_t *d_flushed_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint32_t r = d_flushed[f].owner_row;
        const uint64_t h64 = d_flushed[f].hash64;
        const uint32_t sl = ProbeOrInsertKeySlot(keys, r, h64, d_entries, cap_mask, max_probe);
        if (sl == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_flushed_slots[f] = sl;
    }
}

__global__ void SpillCollectUnclaimedRowsKernel(const uint64_t *global_filter,
                                                const uint32_t *d_active_rows_or_null,
                                                uint64_t num_rows, const uint8_t *d_tile_done,
                                                uint32_t tile_rows, uint32_t *d_out_rows,
                                                uint32_t *d_out_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (d_tile_done[i / tile_rows] != 0u) continue; // Already aggregated in SMEM (ZERO rescan!)
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint32_t pos = atomicAdd(d_out_cnt, 1u);
        d_out_rows[pos] = static_cast<uint32_t>(r);
    }
}

__global__ void SpillMergeFlushedPartialsKernel(GaggAggSet aggs,
                                                const GaggPartialAggState *d_flushed_aggs,
                                                const uint32_t *d_flushed_slots,
                                                const uint32_t *d_slot_gid, uint64_t num_flushed,
                                                AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        const uint32_t sl = d_flushed_slots[f];
        if (sl == kEmptyRowId) continue;
        const uint32_t gid = d_slot_gid[sl];
        AtomicMergePartialToSoa(aggs, soa, gid,
                                d_flushed_aggs + static_cast<size_t>(f) * aggs.num_aggs);
    }
}

__global__ void SpillExtractFlushedWelfordKernel(const GaggPartialAggState *d_flushed_aggs,
                                                 const uint32_t *d_flushed_slots,
                                                 const uint32_t *d_slot_gid, uint64_t num_flushed,
                                                 uint32_t num_aggs, uint32_t agg_idx,
                                                 uint32_t *d_out_gids, uint32_t *d_out_fidx) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        const uint32_t sl = d_flushed_slots[f];
        d_out_gids[f] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
        d_out_fidx[f] = static_cast<uint32_t>(f);
        (void)d_flushed_aggs;
        (void)num_aggs;
        (void)agg_idx;
    }
}

__global__ void SpillGatherFlushedWelfordValsKernel(const GaggPartialAggState *d_flushed_aggs,
                                                    const uint32_t *d_sorted_fidx,
                                                    uint64_t num_flushed, uint32_t num_aggs,
                                                    uint32_t agg_idx, WelfordState *d_out_wf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_flushed;
         i += stride) {
        const uint32_t f = d_sorted_fidx[i];
        const GaggPartialAggState &st = d_flushed_aggs[static_cast<size_t>(f) * num_aggs + agg_idx];
        d_out_wf[i] = WelfordState{st.u3, st.d0, st.d1};
    }
}

__global__ void SpillConvertCompensatedToWelfordKernel(uint64_t num_groups, AggSoaPtrs p,
                                                       WelfordState *d_wf_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        d_wf_out[g] = FinishTwoPassVariance(p.u64_b[g], p.f64_a[g], p.f64_b[g], p.f64_c[g]);
    }
}

__global__ void SpillMergeReducedWelfordKernel(const uint32_t *d_unique_gids,
                                               const WelfordState *d_reduced_wf, uint64_t num_runs,
                                               WelfordState *d_dst_wf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_runs;
         i += stride) {
        const uint32_t g = d_unique_gids[i];
        if (g == kInvalidGroupId) continue;
        d_dst_wf[g] = WelfordMerge(d_dst_wf[g], d_reduced_wf[i]);
    }
}

__global__ void ProbeAllRowsToGidKernel(GaggKeySet keys, const uint64_t *global_filter,
                                        const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                        const uint64_t *d_entries, uint64_t cap_mask,
                                        const uint32_t *d_slot_gid, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids[i] = kInvalidGroupId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t sl = ProbeKeySlotReadOnly(keys, static_cast<uint32_t>(r), h64, d_entries,
                                                 cap_mask);
        d_row_gids[i] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}


} // namespace

int32_t RunA4GlobalHashFused(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                             TenzzaAggResultDesc *result, int32_t device_id,
                             ScratchBudgetTracker &tracker) {
    if (!ctx.has_inline_filter && !ctx.has_inline_key_expr && !ctx.has_inline_agg_expr) {
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }
    if (ctx.keys.num_keys == 0u || ctx.keys.num_keys > 2u ||
        ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kFusedMultiAggMaxAggrs ||
        ctx.has_any_var) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        const bool is_inline_agg = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (ad.has_filter != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            if (is_inline_agg) return TENZZA_AGG_ERR_UNSUPPORTED;
            continue;
        }
        if (IsVarOrStdOp(ad.agg_op)) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT && !is_inline_agg && ad.val_col.is_flex_varchar != 0u &&
            ad.val_transform == TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (IsMinMaxOp(ad.agg_op) && !is_inline_agg && IsRowIdMinMaxCol(ad.val_col)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    }

    auto key_is_fixed64_ok = [&](uint32_t k) -> bool {
        if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
            return IsFixed64EncodableDType(
                static_cast<int32_t>(ctx.inline_exprs.key_progs[k].output_dtype));
        }
        return ctx.keys.cols[k].is_flex_varchar == 0u &&
               IsFixed64EncodableDType(ctx.keys.cols[k].dtype);
    };
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (!key_is_fixed64_ok(k)) return TENZZA_AGG_ERR_UNSUPPORTED;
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
        allow_null_key = false;
    }
    const bool use_inline128 = !use_inline64 && (ctx.keys.num_keys == 2u);
    if (!use_inline64 && !use_inline128) return TENZZA_AGG_ERR_UNSUPPORTED;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        ctx.pending_default_stream_work = false;
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n)
                                : std::min<uint64_t>(n, 65536ULL);
    if (ctx.has_inline_key_expr) est_ndv = std::min<uint64_t>(est_ndv, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    const uint32_t init_extra = use_inline64 ? (allow_null_key ? 2u : 1u) : 0u;
    while (ht_cap > 64ULL &&
           (ht_cap > kFusedMultiAggMaxCap ||
            static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, ht_cap + init_extra, false,
                                                      true)) > kFusedMultiAggMaxSoaBytes)) {
        ht_cap >>= 1u;
    }
    if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;

    uint32_t fused_wps = 0u;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        fused_wps += AggCombWordsPerSlot(ctx.aggs.aggs[a], /*bypass_varchar_mm=*/true);
    }
    constexpr uint32_t kFusedMaxDynPoolWords = 4096u; // 32 KiB dynamic SMEM (total < 40 KiB)
    uint32_t fused_comb_slots = 64u;
    if (fused_wps * 256u <= kFusedMaxDynPoolWords) fused_comb_slots = 256u;
    else if (fused_wps * 128u <= kFusedMaxDynPoolWords) fused_comb_slots = 128u;
    const uint32_t fused_pool_words =
        (fused_wps * fused_comb_slots <= kFusedMaxDynPoolWords) ? (fused_wps * fused_comb_slots)
                                                                : 0u;
    const size_t fused_dyn_smem = static_cast<size_t>(fused_pool_words) * sizeof(SmemWord64);

    auto *d_flags_ptr = reinterpret_cast<uint32_t *>(sc.d_base());
    DeviceBuf d_row_slots;
    if (ctx.has_any_distinct) {
        if (!d_row_slots.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint32_t extra_slots = allow_null_key ? 2u : 1u;
    const bool has_filt = ctx.has_inline_filter;
    const bool has_ekey_or_eagg = (ctx.has_inline_key_expr || ctx.has_inline_agg_expr);

    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;

    if (ctx.d_inline_exprs == nullptr) return TENZZA_AGG_ERR_UNSUPPORTED;
    const GaggDeviceCol key0 = ctx.keys.cols[0];
    const GaggDeviceCol key1 = (ctx.keys.num_keys >= 2u) ? ctx.keys.cols[1] : GaggDeviceCol{};

    for (;;) {
        if (ht_cap > kFusedMultiAggMaxCap) return TENZZA_AGG_ERR_UNSUPPORTED;
        const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + extra_slots) : ht_cap;
        const size_t slot_soa_bytes = EstimateAggSoaBytes(ctx.aggs, slot_soa_slots,
                                                          /*alloc_welford=*/false,
                                                          /*skip_distinct=*/true);
        if (static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (tracker.budget_bytes > 0ULL &&
            !tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }

        if (use_inline64) {
            if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + extra_slots) * sizeof(uint32_t),
                                    &tracker)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        } else {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_k0.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_k1.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        }
        if (!d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) return TENZZA_AGG_ERR_UNSUPPORTED;
        BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
        if (!AllocAndInitAggSoa(ctx.aggs, slot_soa_slots, sba, stream, slot_soa,
                                /*alloc_welford=*/false, /*skip_distinct=*/true)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }

        auto *flags = d_flags_ptr;
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        uint32_t *d_rs_ptr = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;

        if (use_inline64) {
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_inline_rep.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap + extra_slots) * sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint8_t p32 = inline_pair32 ? 1u : 0u;
            const uint8_t anull = allow_null_key ? 1u : 0u;
            auto launch64 = [&](auto cs_tag) {
                constexpr uint32_t kCS = decltype(cs_tag)::value;
                if (has_filt && has_ekey_or_eagg) {
                    A4InsertInline64MultiAggFusedKernel<true, true, kCS>
                        <<<igrid, kBlockThreads, fused_dyn_smem, stream>>>(
                            key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                            ht_cap, max_probe, fused_pool_words, d_rs_ptr, &flags[0], &flags[2]);
                } else if (has_filt) {
                    A4InsertInline64MultiAggFusedKernel<true, false, kCS>
                        <<<igrid, kBlockThreads, fused_dyn_smem, stream>>>(
                            key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                            ht_cap, max_probe, fused_pool_words, d_rs_ptr, &flags[0], &flags[2]);
                } else {
                    A4InsertInline64MultiAggFusedKernel<false, true, kCS>
                        <<<igrid, kBlockThreads, fused_dyn_smem, stream>>>(
                            key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                            ht_cap, max_probe, fused_pool_words, d_rs_ptr, &flags[0], &flags[2]);
                }
            };
            if (fused_comb_slots == 256u) launch64(std::integral_constant<uint32_t, 256u>{});
            else if (fused_comb_slots == 128u) launch64(std::integral_constant<uint32_t, 128u>{});
            else launch64(std::integral_constant<uint32_t, 64u>{});
            if (!LaunchA4CountOccupiedInline64Extra(
                    stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, extra_slots,
                    &flags[1])) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            auto launch128 = [&](auto cs_tag) {
                constexpr uint32_t kCS = decltype(cs_tag)::value;
                if (has_filt && has_ekey_or_eagg) {
                    A4InsertInline128MultiAggFusedKernel<true, true, kCS>
                        <<<igrid, kBlockThreads, fused_dyn_smem, stream>>>(
                            key0, key1, ctx.aggs, ctx.d_inline_exprs, d_act_rows, n,
                            d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                            slot_soa, ht_cap - 1ULL, max_probe, fused_pool_words, d_rs_ptr,
                            &flags[0], &flags[2]);
                } else if (has_filt) {
                    A4InsertInline128MultiAggFusedKernel<true, false, kCS>
                        <<<igrid, kBlockThreads, fused_dyn_smem, stream>>>(
                            key0, key1, ctx.aggs, ctx.d_inline_exprs, d_act_rows, n,
                            d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                            slot_soa, ht_cap - 1ULL, max_probe, fused_pool_words, d_rs_ptr,
                            &flags[0], &flags[2]);
                } else {
                    A4InsertInline128MultiAggFusedKernel<false, true, kCS>
                        <<<igrid, kBlockThreads, fused_dyn_smem, stream>>>(
                            key0, key1, ctx.aggs, ctx.d_inline_exprs, d_act_rows, n,
                            d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                            slot_soa, ht_cap - 1ULL, max_probe, fused_pool_words, d_rs_ptr,
                            &flags[0], &flags[2]);
                }
            };
            if (fused_comb_slots == 256u) launch128(std::integral_constant<uint32_t, 256u>{});
            else if (fused_comb_slots == 128u) launch128(std::integral_constant<uint32_t, 128u>{});
            else launch128(std::integral_constant<uint32_t, 64u>{});
            if (!LaunchA4CountOccupiedSlots(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                            d_entries.As<uint64_t>(), ht_cap, &flags[1])) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }

        uint32_t h_f[3] = {0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[2] != 0u) {
            if (ctx.d_external_overflow_flag != nullptr) {
                const uint32_t one = 1u;
                (void)StageH2DAsync(ctx.d_external_overflow_flag, &one, sizeof(uint32_t), stream);
            }
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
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
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_slot_gid;
    StreamSyncGuard stream_guard;
    auto *flags = d_flags_ptr;
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);

    if (ctx.has_any_distinct) {
        const size_t slot_gid_count =
            static_cast<size_t>(use_inline64 ? (ht_cap + extra_slots) : ht_cap);
        if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }
    uint32_t *d_sg_ptr = ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr;
    const uint32_t cgrid = std::max<uint32_t>(1u, GridBlocksFor(ht_cap));
    const bool compact_ok =
        use_inline64
            ? LaunchA4CompactInline64MultiAggExtra(
                  stream, cgrid, ctx.aggs, d_inline_keys.As<uint64_t>(),
                  d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, extra_slots, d_sg_ptr,
                  d_rep_rows.As<uint32_t>(), soa, &flags[1])
            : LaunchA4CompactSlotsMultiAgg(stream, cgrid, ctx.aggs, d_entries.As<uint64_t>(),
                                           slot_soa, ht_cap, d_sg_ptr, d_rep_rows.As<uint32_t>(),
                                           soa, &flags[1]);
    if (!compact_ok) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_distinct) {
        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
        if (!LaunchMapSlotsToGids(stream, rgrid, d_row_slots.As<uint32_t>(),
                                  d_slot_gid.As<uint32_t>(), n, d_row_slots.As<uint32_t>())) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], nullptr, d_act_rows,
                d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/false, result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    stream_guard.Disarm();
    result->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


// ---------------------------------------------------------------------------
// A2 -> A4 Zero-Rescan Mid-Scan Spill Merger
// ---------------------------------------------------------------------------

int32_t RunA4FromSpill(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                       TenzzaAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker, const SpillHandoff &handoff,
                       hipStream_t stream, uint8_t *h_meta) {
    (void)device_id;
    const uint64_t n = ctx.active_row_count;
    // Collect ONLY unclaimed tile rows (rows in tiles with tile_done == 0; NEVER rescans SMEM rows!).
    DeviceBuf d_unclaimed_rows;
    DeviceBuf d_unclaimed_cnt;
    if (!d_unclaimed_rows.Alloc(static_cast<size_t>(std::max<uint64_t>(1ULL, n)) * sizeof(uint32_t),
                                &tracker) ||
        !d_unclaimed_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_unclaimed_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    SpillCollectUnclaimedRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                      stream>>>(
        ctx.aggs.global_filter, ctx.d_active_rows, n, handoff.d_tile_done, handoff.tile_rows,
        d_unclaimed_rows.As<uint32_t>(), d_unclaimed_cnt.As<uint32_t>());
    uint32_t num_unclaimed = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_unclaimed_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&num_unclaimed, h_meta, sizeof(uint32_t));
    d_unclaimed_cnt.Reset();

    // Concatenate overflow_rows + unclaimed_rows into a single remaining-rows vector (zero SMEM rows!).
    const uint64_t num_rem = handoff.num_overflow_rows + static_cast<uint64_t>(num_unclaimed);
    DeviceBuf d_rem_rows;
    if (num_rem > 0ULL) {
        if (!d_rem_rows.Alloc(static_cast<size_t>(num_rem) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (handoff.num_overflow_rows > 0ULL) {
            if (HipFail(hipMemcpyAsync(d_rem_rows.ptr, handoff.d_overflow_rows,
                                       static_cast<size_t>(handoff.num_overflow_rows) *
                                           sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (num_unclaimed > 0u) {
            if (HipFail(hipMemcpyAsync(d_rem_rows.As<uint32_t>() + handoff.num_overflow_rows,
                                       d_unclaimed_rows.ptr,
                                       static_cast<size_t>(num_unclaimed) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }
    if (tracker.budget_bytes > 0ULL) {
        if (!SyncAndReset(stream, d_unclaimed_rows)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint64_t total_probes = handoff.num_flushed + num_rem;
    if (total_probes == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A2_SMEM_SPILL, result);
    }

    const uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, total_probes)
                                : std::min<uint64_t>(total_probes, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));

    DeviceBuf d_flushed_slots;
    DeviceBuf d_rem_slots;
    DeviceBuf d_flags;
    if ((handoff.num_flushed > 0ULL &&
         !d_flushed_slots.Alloc(static_cast<size_t>(handoff.num_flushed) * sizeof(uint32_t),
                                &tracker)) ||
        (num_rem > 0ULL &&
         !d_rem_slots.Alloc(static_cast<size_t>(num_rem) * sizeof(uint32_t), &tracker)) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_entries;
    uint32_t out_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        if (handoff.num_flushed > 0ULL) {
            SpillInsertFlushedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(handoff.num_flushed)),
                                       kBlockThreads, 0, stream>>>(
                ctx.keys, handoff.d_flushed_keys, handoff.num_flushed, d_entries.As<uint64_t>(),
                ht_cap - 1ULL, max_probe, d_flushed_slots.As<uint32_t>(), &flags[0]);
        }
        if (num_rem > 0ULL) {
            const uint32_t igrid =
                std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rem)));
            if (!LaunchA4InsertRows(stream, igrid, ctx.keys, nullptr, d_rem_rows.As<uint32_t>(),
                                    num_rem, d_entries.As<uint64_t>(), nullptr, ht_cap - 1ULL,
                                    max_probe, d_rem_slots.As<uint32_t>(), &flags[0],
                                    /*fused_count=*/false)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (!LaunchA4CountOccupiedSlots(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                        d_entries.As<uint64_t>(), ht_cap, &flags[1])) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, total_probes * 4ULL));
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < total_probes) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) {
                return TENZZA_AGG_ERR_OVERFLOW;
            }
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A2_SMEM_SPILL, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_slot_gid;
    DeviceBuf d_rep_rows;
    if (!d_slot_gid.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), &tracker) ||
        !d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (!LaunchA4CompactSlots(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                              d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                              d_rep_rows.As<uint32_t>(), &flags[1])) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    // Step 1: Merge flushed SMEM partial states (ZERO rescan of SMEM rows!).
    if (handoff.num_flushed > 0ULL) {
        SpillMergeFlushedPartialsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(handoff.num_flushed)),
                                          kBlockThreads, 0, stream>>>(
            ctx.aggs, handoff.d_flushed_aggs, d_flushed_slots.As<uint32_t>(),
            d_slot_gid.As<uint32_t>(), handoff.num_flushed, soa);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Step 2: Aggregate ONLY remaining rows (overflow + unclaimed tiles) into the same SoA!
    if (num_rem > 0ULL) {
        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rem));
        const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
        if (!LaunchA4AggregateRows(stream, agrid, ctx.aggs, d_rem_rows.As<uint32_t>(),
                                   d_rem_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rem,
                                   out_groups, soa)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (ctx.has_any_var) {
            if (!LaunchA4VariancePass2(stream, agrid, ctx.aggs, d_rem_rows.As<uint32_t>(),
                                       d_rem_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(),
                                       num_rem, soa)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    // Step 3: Exact parallel Welford merge of flushed SMEM variance partials + remaining rows!
    std::vector<DeviceBuf> wf_bufs;
    if (ctx.has_any_var) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (!IsVarOrStdOp(ctx.aggs.aggs[a].agg_op)) continue;
            DeviceBuf wf_dst;
            if (!wf_dst.Alloc(static_cast<size_t>(out_groups) * sizeof(WelfordState), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            SpillConvertCompensatedToWelfordKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)),
                                                     kBlockThreads, 0, stream>>>(
                out_groups, soa.ptrs[a], wf_dst.As<WelfordState>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

            if (handoff.num_flushed > 0ULL) {
                const size_t nf = static_cast<size_t>(handoff.num_flushed);
                DeviceBuf d_fgids;
                DeviceBuf d_fgids_s;
                DeviceBuf d_fidx;
                DeviceBuf d_fidx_s;
                DeviceBuf d_fwf;
                DeviceBuf d_ugid;
                DeviceBuf d_rwf;
                DeviceBuf d_nruns;
                size_t sort_tmp = 0u;
                size_t red_tmp = 0u;
                if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                        nullptr, sort_tmp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), nf, false, nullptr)) ||
                    HipFail(tenzza::runtime::prim::ReduceByKey(
                        nullptr, red_tmp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), static_cast<const WelfordState *>(nullptr),
                        static_cast<WelfordState *>(nullptr), static_cast<uint32_t *>(nullptr),
                        WelfordMergeOp{}, nf, nullptr))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                DeviceBuf d_tmp;
                const size_t tmp_sz = std::max<size_t>(kScratchAlign, std::max(sort_tmp, red_tmp));
                if (!d_fgids.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fgids_s.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fidx.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fidx_s.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fwf.Alloc(nf * sizeof(WelfordState), &tracker) ||
                    !d_ugid.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_rwf.Alloc(nf * sizeof(WelfordState), &tracker) ||
                    !d_nruns.Alloc(sizeof(uint32_t), &tracker) ||
                    !d_tmp.Alloc(tmp_sz, &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(nf));
                SpillExtractFlushedWelfordKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    handoff.d_flushed_aggs, d_flushed_slots.As<uint32_t>(),
                    d_slot_gid.As<uint32_t>(), nf, ctx.aggs.num_aggs, a, d_fgids.As<uint32_t>(),
                    d_fidx.As<uint32_t>());
                size_t st = d_tmp.bytes;
                if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                        d_tmp.ptr, st, d_fgids.As<uint32_t>(), d_fgids_s.As<uint32_t>(),
                        d_fidx.As<uint32_t>(), d_fidx_s.As<uint32_t>(), nf, false, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                SpillGatherFlushedWelfordValsKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    handoff.d_flushed_aggs, d_fidx_s.As<uint32_t>(), nf, ctx.aggs.num_aggs, a,
                    d_fwf.As<WelfordState>());
                size_t rt = d_tmp.bytes;
                if (HipFail(tenzza::runtime::prim::ReduceByKey(
                        d_tmp.ptr, rt, d_fgids_s.As<uint32_t>(), d_ugid.As<uint32_t>(),
                        d_fwf.As<WelfordState>(), d_rwf.As<WelfordState>(), d_nruns.As<uint32_t>(),
                        WelfordMergeOp{}, nf, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                uint32_t nruns = 0u;
                if (HipFail(hipMemcpyAsync(h_meta, d_nruns.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&nruns, h_meta, sizeof(uint32_t));
                if (nruns > 0u) {
                    SpillMergeReducedWelfordKernel<<<std::max<uint32_t>(1u, GridBlocksFor(nruns)),
                                                     kBlockThreads, 0, stream>>>(
                        d_ugid.As<uint32_t>(), d_rwf.As<WelfordState>(), nruns,
                        wf_dst.As<WelfordState>());
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            soa.ptrs[a].wf = wf_dst.As<WelfordState>();
            wf_bufs.push_back(std::move(wf_dst));
        }
    }

    // Step 4: COUNT(DISTINCT) if requested (needs per-row group_ids).
    if (ctx.has_any_distinct) {
        DeviceBuf d_all_gids;
        if (!d_all_gids.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ProbeAllRowsToGidKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                  stream>>>(
            ctx.keys, ctx.aggs.global_filter, ctx.d_active_rows, n, d_entries.As<uint64_t>(),
            ht_cap - 1ULL, d_slot_gid.As<uint32_t>(), d_all_gids.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows,
                d_all_gids.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, h_meta, ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/ctx.has_any_var, result,
                                                tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
