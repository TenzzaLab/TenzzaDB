// SPDX-License-Identifier: Apache-2.0
// Universal N-Key (1..8 keys) bit-width planner, JIT pack/HT emitter, and Lane-Refill selector.

#include "fused_agg_nkey.hpp"

#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_cast_spec.hpp"

#include <algorithm>
#include <limits>
#include <string>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

uint8_t BitsNeededForSpan(uint64_t max_offset) {
    if (max_offset == 0ULL) return 1u;
    uint8_t bits = 0u;
    uint64_t v = max_offset;
    while (v != 0ULL) {
        ++bits;
        v >>= 1u;
    }
    return bits;
}

uint8_t NativeKeyDTypeBits(uint8_t dt, uint8_t is_dict_code) {
    if (is_dict_code != 0u) return 32u;
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:   return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:  return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:  return 64u;
    // Exclude F32/F64 from lossy inline order-key packing so signed zero (-0.0 vs +0.0)
    // is preserved via rep_row_id while still merging -0.0 == +0.0 into one group.
    case TENZZA_DTYPE_F32:
    case TENZZA_DTYPE_F64:
    default:                return 0u;
    }
}

struct SignedRange {
    bool known = false;
    int64_t lo = 0LL;
    int64_t hi = 0LL;
};

int64_t FloorDivI64(int64_t v, int64_t u) {
    const int64_t q = v / u;
    const int64_t r = v % u;
    return (r < 0LL) ? (q - 1LL) : q;
}

int64_t CivilYearFromDays(int64_t days) {
    const int64_t z = days + 719468LL;
    const int64_t era = FloorDivI64(z, 146097LL);
    const int64_t off = z - era * 146097LL;
    const int64_t y = (off - off / 1460LL + off / 36524LL - off / 146096LL) / 365LL;
    const int64_t ord = off - (365LL * y + y / 4LL - y / 100LL);
    const int64_t idx = (5LL * ord + 2LL) / 153LL;
    return y + 400LL * era + (idx >= 10LL ? 1LL : 0LL);
}

bool IntDTypeSignedBounds(uint8_t dt, int64_t &lo_out, int64_t &hi_out) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: lo_out = 0LL; hi_out = 1LL; return true;
    case TENZZA_DTYPE_I8:   lo_out = -128LL; hi_out = 127LL; return true;
    case TENZZA_DTYPE_I16:  lo_out = -32768LL; hi_out = 32767LL; return true;
    case TENZZA_DTYPE_I32:  lo_out = -2147483648LL; hi_out = 2147483647LL; return true;
    case TENZZA_DTYPE_I64:
        lo_out = std::numeric_limits<int64_t>::min();
        hi_out = std::numeric_limits<int64_t>::max();
        return true;
    case TENZZA_DTYPE_U8:   lo_out = 0LL; hi_out = 255LL; return true;
    case TENZZA_DTYPE_U16:  lo_out = 0LL; hi_out = 65535LL; return true;
    case TENZZA_DTYPE_U32:  lo_out = 0LL; hi_out = 4294967295LL; return true;
    default:                return false;
    }
}

bool DecodeSignedConstI64(uint8_t dt, uint64_t w, int64_t &val_out) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: val_out = (w != 0ULL) ? 1LL : 0LL; return true;
    case TENZZA_DTYPE_I8:   val_out = static_cast<int64_t>(static_cast<int8_t>(w)); return true;
    case TENZZA_DTYPE_I16:  val_out = static_cast<int64_t>(static_cast<int16_t>(w)); return true;
    case TENZZA_DTYPE_I32:  val_out = static_cast<int64_t>(static_cast<int32_t>(w)); return true;
    case TENZZA_DTYPE_I64:  val_out = static_cast<int64_t>(w); return true;
    case TENZZA_DTYPE_U8:   val_out = static_cast<int64_t>(static_cast<uint8_t>(w)); return true;
    case TENZZA_DTYPE_U16:  val_out = static_cast<int64_t>(static_cast<uint16_t>(w)); return true;
    case TENZZA_DTYPE_U32:  val_out = static_cast<int64_t>(static_cast<uint32_t>(w)); return true;
    case TENZZA_DTYPE_U64:
        if (w <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            val_out = static_cast<int64_t>(w);
            return true;
        }
        return false;
    default:
        return false;
    }
}

bool InferExprKeyRangeBounds(const FusedExprIR &expr,
                             const std::vector<FusedColDesc> &cols,
                             const std::vector<FusedColBounds> &bounds,
                             const FusedAggLiteralPack &literals,
                             SignedRange &out) {
    out = SignedRange{};
    if (!expr.active || expr.output_reg >= kFusedMaxExprRegs) return false;
    if (!expr::IsSignedIntDType(expr.output_dtype) &&
        !expr::IsUnsignedIntDType(expr.output_dtype) &&
        expr.output_dtype != TENZZA_DTYPE_BOOL) {
        return false;
    }

    SignedRange reg_rng[kFusedMaxExprRegs]{};
    int reg_dt[kFusedMaxExprRegs];
    bool reg_is_const[kFusedMaxExprRegs]{};
    int64_t reg_const_i64[kFusedMaxExprRegs]{};
    for (uint32_t i = 0u; i < kFusedMaxExprRegs; ++i) reg_dt[i] = -1;

    constexpr int64_t kDayUs = 86400000000LL;
    constexpr int64_t kDateLimit = 2147483647LL;
    constexpr int64_t kTimeLimit = 9223372036854775807LL;

    for (const auto &ins : expr.instructions) {
        if (ins.dst_reg >= kFusedMaxExprRegs) return false;
        const uint8_t op = ins.opcode;
        const uint8_t dt = ins.result_type;
        SignedRange rng{};
        bool is_c = false;
        int64_t c_val = 0LL;

        switch (op) {
        case TENZZA_EOP_COLUMN: {
            const uint16_t cid = ins.unified_col_idx;
            if (cid < bounds.size() && bounds[cid].has_bounds &&
                bounds[cid].min_val <= bounds[cid].max_val) {
                if (expr::IsSignedIntDType(dt)) {
                    rng = {true, bounds[cid].min_val, bounds[cid].max_val};
                } else if (expr::IsUnsignedIntDType(dt) && dt != TENZZA_DTYPE_U64 &&
                           bounds[cid].min_val >= 0LL) {
                    rng = {true, bounds[cid].min_val, bounds[cid].max_val};
                } else if (dt == TENZZA_DTYPE_BOOL) {
                    rng = {true, 0LL, 1LL};
                }
            }
            if (!rng.known) {
                if (dt == TENZZA_DTYPE_I64 && cid < cols.size() &&
                    (cols[cid].fixed_width == 1u || cols[cid].fixed_width == 2u ||
                     cols[cid].fixed_width == 4u)) {
                    const uint32_t bw = static_cast<uint32_t>(cols[cid].fixed_width) * 8u;
                    const int64_t half = 1LL << (bw - 1u);
                    rng = {true, -half, half - 1LL};
                } else if (dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_U64) {
                    int64_t dlo = 0LL, dhi = 0LL;
                    if (IntDTypeSignedBounds(dt, dlo, dhi)) rng = {true, dlo, dhi};
                }
            }
            break;
        }
        case TENZZA_EOP_CONSTANT:
            if ((ins.flags & 1u) == 0u && ins.const_slot < literals.words.size()) {
                int64_t cv = 0LL;
                if (DecodeSignedConstI64(dt, literals.words[ins.const_slot], cv)) {
                    rng = {true, cv, cv};
                    is_c = true;
                    c_val = cv;
                }
            }
            break;
        case TENZZA_EOP_REFERENCE:
            rng = reg_rng[ins.src0_reg];
            is_c = reg_is_const[ins.src0_reg];
            c_val = reg_const_i64[ins.src0_reg];
            break;
        case TENZZA_EOP_EXTRACT_QUARTER: rng = {true, 1LL, 4LL}; break;
        case TENZZA_EOP_EXTRACT_DOW:     rng = {true, 0LL, 6LL}; break;
        case TENZZA_EOP_EXTRACT_MONTH:   rng = {true, 1LL, 12LL}; break;
        case TENZZA_EOP_EXTRACT_HOUR:    rng = {true, 0LL, 23LL}; break;
        case TENZZA_EOP_EXTRACT_DAY:     rng = {true, 1LL, 31LL}; break;
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_SECOND:  rng = {true, 0LL, 59LL}; break;
        case TENZZA_EOP_EXTRACT_WEEK:    rng = {true, 1LL, 53LL}; break;
        case TENZZA_EOP_EXTRACT_DOY:     rng = {true, 1LL, 366LL}; break;
        case TENZZA_EOP_SIGN:            rng = {true, -1LL, 1LL}; break;
        case TENZZA_EOP_EXTRACT_YEAR: {
            const int sdt = reg_dt[ins.src0_reg];
            if (sdt == TENZZA_DTYPE_I32 || sdt == TENZZA_DTYPE_I64) {
                const bool is_date = (sdt == TENZZA_DTYPE_I32);
                const int64_t lim = is_date ? kDateLimit : kTimeLimit;
                int64_t d_lo = 0LL, d_hi = 0LL;
                const auto &sr = reg_rng[ins.src0_reg];
                if (sr.known && sr.lo > -lim && sr.hi < lim) {
                    d_lo = is_date ? sr.lo : FloorDivI64(sr.lo, kDayUs);
                    d_hi = is_date ? sr.hi : FloorDivI64(sr.hi, kDayUs);
                } else {
                    // EXTRACT_YEAR returns NULL on +/-infinity, so all valid outputs are strictly finite.
                    d_lo = is_date ? -(kDateLimit - 1LL) : FloorDivI64(-(kTimeLimit - 1LL), kDayUs);
                    d_hi = is_date ? (kDateLimit - 1LL) : FloorDivI64(kTimeLimit - 1LL, kDayUs);
                }
                const int64_t y_lo = CivilYearFromDays(d_lo);
                const int64_t y_hi = CivilYearFromDays(d_hi);
                if (y_lo <= y_hi) rng = {true, y_lo, y_hi};
            }
            break;
        }
        case TENZZA_EOP_DATE_TRUNC_DAY:
        case TENZZA_EOP_TIMESTAMP_TO_DATE: {
            // DATE_TRUNC_DAY / TIMESTAMP_TO_DATE return raw day counts (I32/I64).
            // Only narrow when input range is strictly finite (no +/-infinity sentinels).
            const int sdt = reg_dt[ins.src0_reg];
            const auto &sr = reg_rng[ins.src0_reg];
            if ((dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64) &&
                (sdt == TENZZA_DTYPE_I32 || sdt == TENZZA_DTYPE_I64) && sr.known) {
                const bool is_date = (sdt == TENZZA_DTYPE_I32);
                const int64_t lim = is_date ? kDateLimit : kTimeLimit;
                if (sr.lo > -lim && sr.hi < lim) {
                    const int64_t d_lo = is_date ? sr.lo : FloorDivI64(sr.lo, kDayUs);
                    const int64_t d_hi = is_date ? sr.hi : FloorDivI64(sr.hi, kDayUs);
                    if (d_lo <= d_hi) rng = {true, d_lo, d_hi};
                }
            }
            break;
        }
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            // NEVER propagate value bounds across logical casts (e.g. DATE -> TIMESTAMP scales by 86400e6!).
            if ((ins.flags & expr::cast::kLogicalCast) != 0u) break;
            if (dt == TENZZA_DTYPE_BOOL) {
                rng = {true, 0LL, 1LL};
                break;
            }
            const int sdt = reg_dt[ins.src0_reg];
            const bool src_int = (sdt >= 0) && (expr::IsIntegerDType(static_cast<uint8_t>(sdt)) ||
                                                sdt == TENZZA_DTYPE_BOOL);
            const bool dst_int = expr::IsIntegerDType(dt);
            const auto &sr = reg_rng[ins.src0_reg];
            if (src_int && dst_int && sr.known) {
                if (dt == TENZZA_DTYPE_U64) {
                    if (sr.lo >= 0LL) rng = sr;
                } else {
                    int64_t dlo = 0LL, dhi = 0LL;
                    if (IntDTypeSignedBounds(dt, dlo, dhi)) {
                        const int64_t clo = std::max(sr.lo, dlo);
                        const int64_t chi = std::min(sr.hi, dhi);
                        if (clo <= chi) rng = {true, clo, chi};
                    }
                }
            }
            break;
        }
        case TENZZA_EOP_MOD: {
            if (expr::IsIntegerDType(dt) && reg_is_const[ins.src1_reg]) {
                const int64_t c = reg_const_i64[ins.src1_reg];
                if (c > 0LL) {
                    const int64_t cm1 = c - 1LL;
                    const bool non_neg = expr::IsUnsignedIntDType(dt) ||
                                         (reg_rng[ins.src0_reg].known && reg_rng[ins.src0_reg].lo >= 0LL);
                    rng = non_neg ? SignedRange{true, 0LL, cm1} : SignedRange{true, -cm1, cm1};
                }
            }
            break;
        }
        case TENZZA_EOP_BIT_AND: {
            if (expr::IsIntegerDType(dt)) {
                const bool c0 = reg_is_const[ins.src0_reg] && reg_const_i64[ins.src0_reg] >= 0LL;
                const bool c1 = reg_is_const[ins.src1_reg] && reg_const_i64[ins.src1_reg] >= 0LL;
                if (c0 && c1) {
                    const int64_t v = reg_const_i64[ins.src0_reg] & reg_const_i64[ins.src1_reg];
                    rng = {true, v, v};
                    is_c = true;
                    c_val = v;
                } else if (c0) {
                    rng = {true, 0LL, reg_const_i64[ins.src0_reg]};
                } else if (c1) {
                    rng = {true, 0LL, reg_const_i64[ins.src1_reg]};
                }
            }
            break;
        }
        case TENZZA_EOP_INT_DIV: {
            if (expr::IsIntegerDType(dt) && reg_rng[ins.src0_reg].known &&
                reg_is_const[ins.src1_reg] && reg_const_i64[ins.src1_reg] > 0LL) {
                const int64_t c = reg_const_i64[ins.src1_reg];
                const auto &sr = reg_rng[ins.src0_reg];
                if (!expr::IsUnsignedIntDType(dt) || sr.lo >= 0LL) {
                    rng = {true, sr.lo / c, sr.hi / c};
                }
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN:
            if ((expr::IsIntegerDType(dt) || dt == TENZZA_DTYPE_BOOL) &&
                reg_rng[ins.src1_reg].known && reg_rng[ins.src2_reg].known) {
                rng = {true, std::min(reg_rng[ins.src1_reg].lo, reg_rng[ins.src2_reg].lo),
                       std::max(reg_rng[ins.src1_reg].hi, reg_rng[ins.src2_reg].hi)};
            }
            break;
        case TENZZA_EOP_COALESCE:
            if ((expr::IsIntegerDType(dt) || dt == TENZZA_DTYPE_BOOL) &&
                reg_rng[ins.src0_reg].known && reg_rng[ins.src1_reg].known) {
                rng = {true, std::min(reg_rng[ins.src0_reg].lo, reg_rng[ins.src1_reg].lo),
                       std::max(reg_rng[ins.src0_reg].hi, reg_rng[ins.src1_reg].hi)};
            }
            break;
        default:
            if (dt == TENZZA_DTYPE_BOOL) rng = {true, 0LL, 1LL};
            break;
        }

        if (rng.known && dt != TENZZA_DTYPE_U64) {
            int64_t dlo = 0LL, dhi = 0LL;
            if (IntDTypeSignedBounds(dt, dlo, dhi)) {
                rng.lo = std::max(rng.lo, dlo);
                rng.hi = std::min(rng.hi, dhi);
                if (rng.lo > rng.hi) rng = SignedRange{};
            }
        }
        reg_rng[ins.dst_reg] = rng;
        reg_dt[ins.dst_reg] = static_cast<int>(dt);
        reg_is_const[ins.dst_reg] = is_c;
        reg_const_i64[ins.dst_reg] = c_val;
    }

    out = reg_rng[expr.output_reg];
    return out.known && out.lo <= out.hi;
}

bool ExprHasHeavyOp(const FusedExprIR &expr) {
    if (!expr.active) return false;
    for (const auto &ins : expr.instructions) {
        switch (ins.opcode) {
        case TENZZA_EOP_CASE_WHEN:
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
        case TENZZA_EOP_DECIMAL_DIV:
        case TENZZA_EOP_DECIMAL128_DIV:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_POW:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_EXP:
        case TENZZA_EOP_SQRT:
            return true;
        default:
            break;
        }
    }
    return false;
}

} // namespace

bool PlanFusedKeyPacking(FusedAggStructuralIR &ir,
                         const std::vector<FusedColBounds> &bounds,
                         FusedAggLiteralPack &literals,
                         uint64_t key_bias_u64_out[kFusedMaxGroupedKeys]) {
    ir.key_pack = FusedKeyPackPlan{};
    for (uint32_t k = 0u; k < kFusedMaxGroupedKeys; ++k) key_bias_u64_out[k] = 0ULL;
    if (ir.num_keys == 0u || ir.num_keys > kFusedMaxGroupedKeys) return false;

    uint8_t any_null = 0u;
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        if (ir.keys[k].nullable != 0u) any_null = 1u;
    }
    ir.key_pack.key_has_nulls = any_null;
    ir.key_has_nulls = any_null;

    // Fast path: single scalar or dict-code key -> direct 64-bit HT (uses ht_cap+1 null slot).
    if (ir.num_keys == 1u) {
        const uint8_t native_b = NativeKeyDTypeBits(ir.keys[0].dtype, ir.keys[0].is_dict_code);
        if (native_b == 0u) return false;
        ir.key_is_128 = 0u;
        ir.key_pack.key_is_128 = 0u;
        ir.key_pack.single_direct = 1u;
        ir.key_pack.total_bits = 64u;
        auto &f = ir.key_pack.fields[0];
        f.val_bits = 64u;
        f.bit_offset = 0u;
        f.is_dict_code = ir.keys[0].is_dict_code;
        return true;
    }

    // Multi-key (2..8 keys): determine tightest provably exact bit-width per key.
    uint8_t vbits[kFusedMaxGroupedKeys]{};
    uint8_t has_bias[kFusedMaxGroupedKeys]{};
    uint64_t bias_val[kFusedMaxGroupedKeys]{};
    uint32_t sum_val_bits = 0u;
    uint32_t sum_with_null = 0u;

    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const auto &ki = ir.keys[k];
        uint8_t nb = NativeKeyDTypeBits(ki.dtype, ki.is_dict_code);
        if (nb == 0u) return false;

        uint8_t chosen_bits = nb;
        bool use_bias = false;
        uint64_t b_u64 = 0ULL;

        if (ki.is_expr == 0u && ki.unified_col_idx < ir.cols.size()) {
            const auto &cd = ir.cols[ki.unified_col_idx];
            const auto &bnd = bounds[ki.unified_col_idx];
            if (ki.is_dict_code != 0u) {
                if (bnd.is_dict_card && bnd.dict_max_code < 0xFFFFFFFFu) {
                    const uint8_t tb = BitsNeededForSpan(static_cast<uint64_t>(bnd.dict_max_code));
                    if (tb < chosen_bits) chosen_bits = tb;
                }
            } else if (expr::IsSignedIntDType(ki.dtype)) {
                if (bnd.has_bounds && bnd.min_val <= bnd.max_val &&
                    bnd.min_val > std::numeric_limits<int64_t>::min()) {
                    const uint64_t span =
                        static_cast<uint64_t>(bnd.max_val) - static_cast<uint64_t>(bnd.min_val);
                    const uint8_t tb = BitsNeededForSpan(span);
                    if (tb < chosen_bits) {
                        chosen_bits = tb;
                        use_bias = true;
                        b_u64 = static_cast<uint64_t>(bnd.min_val);
                    }
                } else if (ki.dtype == TENZZA_DTYPE_I64 &&
                           (cd.fixed_width == 1u || cd.fixed_width == 2u || cd.fixed_width == 4u)) {
                    chosen_bits = static_cast<uint8_t>(cd.fixed_width * 8u);
                    use_bias = true;
                    b_u64 = static_cast<uint64_t>(-(1LL << (chosen_bits - 1u)));
                }
            } else if (expr::IsUnsignedIntDType(ki.dtype)) {
                if (bnd.has_bounds && bnd.min_val >= 0LL && bnd.max_val >= bnd.min_val &&
                    ki.dtype != TENZZA_DTYPE_U64) {
                    const uint64_t span =
                        static_cast<uint64_t>(bnd.max_val) - static_cast<uint64_t>(bnd.min_val);
                    const uint8_t tb = BitsNeededForSpan(span);
                    if (tb < chosen_bits) {
                        chosen_bits = tb;
                        use_bias = true;
                        b_u64 = static_cast<uint64_t>(bnd.min_val);
                    }
                }
            }
        } else if (ki.is_expr != 0u && ki.expr.active) {
            SignedRange er{};
            if (InferExprKeyRangeBounds(ki.expr, ir.cols, bounds, literals, er)) {
                if (expr::IsSignedIntDType(ki.dtype)) {
                    if (er.lo > std::numeric_limits<int64_t>::min()) {
                        const uint64_t span =
                            static_cast<uint64_t>(er.hi) - static_cast<uint64_t>(er.lo);
                        const uint8_t tb = BitsNeededForSpan(span);
                        if (tb < chosen_bits) {
                            chosen_bits = tb;
                            use_bias = true;
                            b_u64 = static_cast<uint64_t>(er.lo);
                        }
                    }
                } else if (expr::IsUnsignedIntDType(ki.dtype)) {
                    if (er.lo >= 0LL) {
                        const uint64_t span =
                            static_cast<uint64_t>(er.hi) - static_cast<uint64_t>(er.lo);
                        const uint8_t tb = BitsNeededForSpan(span);
                        if (tb < chosen_bits) {
                            chosen_bits = tb;
                            use_bias = true;
                            b_u64 = static_cast<uint64_t>(er.lo);
                        }
                    }
                }
            }
        }

        vbits[k] = chosen_bits;
        has_bias[k] = use_bias ? 1u : 0u;
        bias_val[k] = b_u64;
        sum_val_bits += chosen_bits;
        sum_with_null += chosen_bits + (ki.nullable != 0u ? 1u : 0u);
    }

    if (sum_val_bits > 128u) return false;

    auto register_bias = [&](uint32_t k) -> bool {
        if (has_bias[k] == 0u) return true;
        if (literals.words.size() >= 65534u) return false;
        ir.key_pack.fields[k].has_bias = 1u;
        ir.key_pack.fields[k].bias_const_slot = static_cast<uint16_t>(literals.words.size());
        literals.words.push_back(bias_val[k]);
        key_bias_u64_out[k] = bias_val[k];
        return true;
    };

    // Pack into single uint64_t when total value + validity bits <= 64.
    if (sum_with_null <= 64u) {
        ir.key_is_128 = 0u;
        ir.key_pack.key_is_128 = 0u;
        ir.key_pack.single_direct = 0u;
        ir.key_pack.total_bits = static_cast<uint8_t>(sum_with_null);
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            auto &f = ir.key_pack.fields[k];
            f.val_bits = vbits[k];
            f.bit_offset = bit;
            f.is_dict_code = ir.keys[k].is_dict_code;
            bit = static_cast<uint8_t>(bit + vbits[k]);
            if (ir.keys[k].nullable != 0u) {
                f.has_null_bit = 1u;
                f.null_bit_pos = bit;
                ++bit;
            }
            if (!register_bias(k)) return false;
        }
        return true;
    }

    // Pack into 128-bit (k0, k1) with 8-bit nmask stored in d_ent[40:33].
    // Try First-Fit Decreasing into the two 64-bit words first (zero cross-word straddling),
    // falling back to sequential 128-bit packing if needed (always succeeds when sum_val_bits<=128).
    ir.key_is_128 = 1u;
    ir.key_pack.key_is_128 = 1u;
    ir.key_pack.single_direct = 0u;
    ir.key_pack.total_bits = static_cast<uint8_t>(sum_val_bits);

    uint32_t order[kFusedMaxGroupedKeys];
    for (uint32_t k = 0u; k < ir.num_keys; ++k) order[k] = k;
    std::stable_sort(order, order + ir.num_keys,
                     [&](uint32_t a, uint32_t b) { return vbits[a] > vbits[b]; });

    uint32_t used[2] = {0u, 0u};
    uint8_t placed_off[kFusedMaxGroupedKeys]{};
    bool ffd_ok = true;
    for (uint32_t idx = 0u; idx < ir.num_keys; ++idx) {
        const uint32_t k = order[idx];
        const uint32_t sz = vbits[k];
        if (used[0] + sz <= 64u) {
            placed_off[k] = static_cast<uint8_t>(used[0]);
            used[0] += sz;
        } else if (used[1] + sz <= 64u) {
            placed_off[k] = static_cast<uint8_t>(64u + used[1]);
            used[1] += sz;
        } else {
            ffd_ok = false;
            break;
        }
    }

    if (!ffd_ok) {
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            placed_off[k] = bit;
            bit = static_cast<uint8_t>(bit + vbits[k]);
        }
    }

    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        auto &f = ir.key_pack.fields[k];
        f.val_bits = vbits[k];
        f.bit_offset = placed_off[k];
        f.has_null_bit = 0u; // Null mask is stored in d_ent[40:33] for 128-bit keys.
        f.is_dict_code = ir.keys[k].is_dict_code;
        if (!register_bias(k)) return false;
    }
    return true;
}

bool ShouldEnableLaneRefill(const FusedAggStructuralIR &ir) {
    if (ir.mode == FusedAggMode::BitmaskFilterF0) return false;
    if (ir.num_dfor_slots > 0u) return false;
    const bool has_filter =
        (ir.has_filter_prog != 0u) || (ir.has_global_filter_bits != 0u) || (ir.has_sip_bloom != 0u);
    if (!has_filter) return false;

    if (ir.num_aggs >= 3u) return true;
    if (ir.mode == FusedAggMode::GroupedB3Coalesced) return true;
    if (ir.num_keys > 0u && ir.key_is_128 != 0u) return true;
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        if (ir.keys[k].is_expr != 0u && ExprHasHeavyOp(ir.keys[k].expr)) return true;
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        if (ir.aggs[a].is_expr != 0u && ExprHasHeavyOp(ir.aggs[a].expr)) return true;
        if (ir.aggs[a].input_dtype == TENZZA_DTYPE_I128) return true;
    }
    return false;
}

namespace detail {

void EmitFusedNKeyPack(const FusedAggStructuralIR &ir,
                       const string kv[kFusedMaxGroupedKeys],
                       const string kok[kFusedMaxGroupedKeys],
                       const string &indent,
                       string &body) {
    const auto &kp = ir.key_pack;
    auto field_raw_expr = [&](uint32_t k) -> string {
        const auto &ki = ir.keys[k];
        const auto &f = kp.fields[k];
        string raw;
        if (f.is_dict_code != 0u) {
            raw = "Word(" + kv[k] + ")";
        } else if (f.has_bias != 0u) {
            const bool is_sgn = expr::IsSignedIntDType(ki.dtype);
            const string cast_v = is_sgn ? ("Word(Int(" + kv[k] + "))") : ("Word(" + kv[k] + ")");
            raw = "(" + cast_v + " - d_consts[" + to_string(f.bias_const_slot) + "])";
        } else {
            raw = "encodeOrder64(" + kv[k] + "," + to_string(ki.dtype) + ")";
        }
        if (f.val_bits < 64u) {
            const uint64_t mask = (1ULL << f.val_bits) - 1ULL;
            raw = "(" + raw + " & " + to_string(mask) + "ULL)";
        }
        return raw;
    };

    if (kp.key_is_128 == 0u) {
        if (kp.single_direct != 0u) {
            const auto &f0 = kp.fields[0];
            const string val_e = (f0.is_dict_code != 0u)
                                     ? ("Word(" + kv[0] + ")")
                                     : ("encodeOrder64(" + kv[0] + "," + to_string(ir.keys[0].dtype) + ")");
            if (ir.keys[0].nullable != 0u) {
                body += indent + "const bool key_null = !" + kok[0] + "; const Word key64 = key_null ? 0ULL : " + val_e + ";\n";
            } else {
                body += indent + "const bool key_null = false; const Word key64 = " + val_e + ";\n";
            }
            return;
        }
        body += indent + "const bool key_null = false; Word key64 = 0ULL;\n";
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            const auto &f = kp.fields[k];
            const string fv = field_raw_expr(k);
            const string shifted = (f.bit_offset == 0u) ? fv : ("(" + fv + " << " + to_string(f.bit_offset) + "u)");
            if (f.has_null_bit != 0u) {
                body += indent + "if (" + kok[k] + ") key64 |= " + shifted + " | (1ULL << " +
                        to_string(f.null_bit_pos) + "u);\n";
            } else {
                body += indent + "key64 |= " + shifted + ";\n";
            }
        }
        return;
    }

    body += indent + "uint32_t nmask = 0u; Word k0_enc = 0ULL, k1_enc = 0ULL;\n";
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const auto &f = kp.fields[k];
        const string fv = field_raw_expr(k);
        auto emit_place = [&](const string &ind) {
            const uint32_t off = f.bit_offset;
            const uint32_t bits = f.val_bits;
            if (off + bits <= 64u) {
                body += ind + "k0_enc |= " + (off == 0u ? fv : ("(" + fv + " << " + to_string(off) + "u)")) + ";\n";
            } else if (off >= 64u) {
                const uint32_t sh = off - 64u;
                body += ind + "k1_enc |= " + (sh == 0u ? fv : ("(" + fv + " << " + to_string(sh) + "u)")) + ";\n";
            } else {
                body += ind + "{ const Word fv = " + fv + "; k0_enc |= (fv << " + to_string(off) +
                        "u); k1_enc |= (fv >> " + to_string(64u - off) + "u); }\n";
            }
        };
        if (ir.keys[k].nullable != 0u) {
            body += indent + "if (" + kok[k] + ") {\n";
            emit_place(indent + "    ");
            body += indent + "} else { nmask |= " + to_string(1u << k) + "u; }\n";
        } else {
            emit_place(indent);
        }
    }
}

void EmitGlobalHtProbeHelpers(bool key_is_128, bool noinline_probe, string &src) {
    const string q = noinline_probe ? "__noinline__" : "__forceinline__";
    if (!key_is_128) {
        src += "\n__device__ " + q + " uint32_t probeGlobal64(Word* d_keys, uint32_t* d_rep, Word ht_cap, Word key, bool is_null, uint32_t rrow, uint32_t* d_grow) {";
        src += R"rtc(
    if (is_null) { const uint32_t ns = uint32_t(ht_cap + 1ULL); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ns]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ns], 0xFFFFFFFFu, rrow); return ns; }
    if (key == ~0ULL) { const uint32_t ss = uint32_t(ht_cap); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ss]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ss], 0xFFFFFFFFu, rrow); return ss; }
    const Word mask = ht_cap - 1ULL, max_p = ht_cap < 256ULL ? ht_cap : 256ULL;
    Word sl = splitMix64(key) & mask;
    for (Word st = 0ULL; st < max_p; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&d_keys[sl]);
        if (cur == key) return uint32_t(sl);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_keys[sl], ~0ULL, key);
            if (prev == ~0ULL) { d_rep[sl] = rrow; return uint32_t(sl); }
            if (prev == key) return uint32_t(sl);
        }
        sl = (sl + 1ULL) & mask;
    }
    atomicOr(d_grow, 1u); return 0xFFFFFFFFu;
}
)rtc";
    } else {
        // 128-bit entry layout (64 bits): bit[63]=0 (guarantees != ~0ULL), bits[62:41]=22b hash tag,
        // bits[40:33]=8b key null mask (up to 8 keys), bit[32]=published, bits[31:0]=rep row_id.
        src += R"rtc(
__device__ __forceinline__ Word hashKey128(Word k0, Word k1, uint32_t nm) {
    Word h = combineHash64(combineHash64(0x243F6A8885A308D3ULL ^ Word(nm), splitMix64(k0)), splitMix64(k1));
    return h ? h : 1ULL;
}
)rtc";
        src += "__device__ " + string(noinline_probe ? "__noinline__ " : "") +
               "uint32_t probeGlobal128(Word* d_ent, Word* d_k0, Word* d_k1, Word ht_cap, Word k0, Word k1, uint32_t nm, uint32_t rrow, uint32_t* d_grow) {\n";
        src += R"rtc(
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(rrow);
    const Word mask = ht_cap - 1ULL, max_p = ht_cap < 256ULL ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    for (Word st = 0ULL; st < max_p && !done; ) {
        Word cur = *reinterpret_cast<const volatile Word*>(&d_ent[sl]);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_ent[sl], ~0ULL, des_pend);
            if (prev == ~0ULL) { d_k0[sl] = k0; d_k1[sl] = k1; __threadfence(); atomicOrU64(&d_ent[sl], 1ULL << 32u); matched = uint32_t(sl); done = true; }
            else cur = prev;
        }
        if (!done) {
            if ((cur >> 33u) == tag_nm && ((cur & (1ULL << 32u)) == 0ULL)) cur = atomicAddU64(&d_ent[sl], 0ULL);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                if ((cur >> 33u) == tag_nm) {
                    __threadfence();
                    if (*reinterpret_cast<const volatile Word*>(&d_k0[sl]) == k0 && *reinterpret_cast<const volatile Word*>(&d_k1[sl]) == k1) { matched = uint32_t(sl); done = true; }
                }
                if (!done) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            } else if ((cur >> 33u) != tag_nm) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            else if (++retries > 65536u) { atomicOr(d_grow, 1u); return 0xFFFFFFFFu; }
        }
    }
    if (!done) atomicOr(d_grow, 1u);
    return matched;
}
)rtc";
    }
}

void EmitSmemHtHelpers(const FusedAggStructuralIR &ir, string &src) {
    if (ir.smem_cap == 0u) return;
    // Strictly cap probe length at 8 when acting as a hot-key cache (est_ndv > smem_cap/2)
    // so cold tail keys miss SMEM in <= 8 probes and spill cleanly to global HT.
    const uint32_t max_probe =
        (ir.smem_bounded_probe != 0u)
            ? std::min<uint32_t>(ir.smem_cap, 8u)
            : ((ir.mode == FusedAggMode::GroupedB2SmemBlock && ir.smem_cap >= 128u)
                   ? 16u
                   : std::min<uint32_t>(ir.smem_cap, 8u));
    const string mp = to_string(max_probe) + "u";
    if (ir.key_is_128 == 0u) {
        src += R"rtc(
__device__ __forceinline__ uint32_t lookupSmem64(Word* rk, uint32_t* rr, uint32_t scap, Word key, bool is_null, uint32_t row) {
    if (is_null) { const uint32_t ls = scap + 1u; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, row); return ls; }
    if (key == ~0ULL) { const uint32_t ls = scap; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, row); return ls; }
    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(splitMix64(key)) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < )rtc" + mp + R"rtc(; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&rk[s]);
        if (cur == key) return s;
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&rk[s], ~0ULL, key);
            if (prev == ~0ULL) { rr[s] = row; return s; }
            if (prev == key) return s;
        }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    } else {
        src += R"rtc(
__device__ __forceinline__ uint32_t lookupSmem128(Word* re, Word* rk0, Word* rk1, uint32_t scap, Word k0, Word k1, uint32_t nm, uint32_t row) {
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(row);
    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(h) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < )rtc" + mp + R"rtc(; ++st) {
        Word cur = *reinterpret_cast<const volatile Word*>(&re[s]); bool claimed = false;
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&re[s], ~0ULL, des_pend);
            if (prev == ~0ULL) { atomicExch(reinterpret_cast<unsigned long long*>(&rk0[s]), (unsigned long long)k0); atomicExch(reinterpret_cast<unsigned long long*>(&rk1[s]), (unsigned long long)k1); __threadfence_block(); atomicOrU64(&re[s], 1ULL << 32u); claimed = true; }
            else cur = prev;
        }
        if (claimed) return s;
        if ((cur >> 33u) == tag_nm) {
            if ((cur & (1ULL << 32u)) == 0ULL) cur = *reinterpret_cast<const volatile Word*>(&re[s]);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                __threadfence_block();
                if (*reinterpret_cast<const volatile Word*>(&rk0[s]) == k0 && *reinterpret_cast<const volatile Word*>(&rk1[s]) == k1) return s;
            } else return 0xFFFFFFFFu;
        }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    }
}

void EmitSipBloomCheck(const FusedAggStructuralIR &ir, const string &indent,
                       const string &reject_stmt, string &body) {
    if (ir.has_sip_bloom == 0u || ir.sip_unified_col_idx >= ir.cols.size()) return;
    const uint32_t sc = ir.sip_unified_col_idx;
    const auto &cd = ir.cols[sc];
    // Never accept DictCodeU32 / VARCHAR or non-scalar dtypes for SIP Bloom.
    if (!IsSipBloomColEligible(cd)) return;
    const string id = to_string(sc);
    string kh_expr;
    switch (cd.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        kh_expr = "splitMix64(Word(Int(c" + id + "_v)))";
        break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
        kh_expr = "splitMix64(Word(c" + id + "_v))";
        break;
    case TENZZA_DTYPE_BOOL:
        kh_expr = "splitMix64((c" + id + "_v != 0) ? 1ULL : 0ULL)";
        break;
    case TENZZA_DTYPE_F32:
        kh_expr = "splitMix64(Word(floatOrderKey(c" + id + "_v)))";
        break;
    case TENZZA_DTYPE_F64:
        kh_expr = "splitMix64(doubleOrderKey(c" + id + "_v))";
        break;
    case TENZZA_DTYPE_I128:
        kh_expr = "combineHash64(splitMix64(Word(Bits(c" + id + "_v))), splitMix64(Word(Bits(c" + id + "_v) >> 64u)))";
        break;
    default:
        return; // Fail open on non-scalar dtypes
    }
    body += indent + "if (!c" + id + "_ok) " + reject_stmt + "\n";
    if (expr::IsSignedIntDType(cd.dtype)) {
        body += indent + "if (d_cols->sip_has_zonemap != 0u && (Int(c" + id +
                "_v) < d_cols->sip_min_i64 || Int(c" + id + "_v) > d_cols->sip_max_i64)) " +
                reject_stmt + "\n";
    }
    body += indent + "if (!sipBloomTest(d_cols->d_sip_bloom_words, d_cols->sip_bloom_num_blocks, " +
            kh_expr + ")) " + reject_stmt + "\n";
}

} // namespace detail
} // namespace tenzza::jit
