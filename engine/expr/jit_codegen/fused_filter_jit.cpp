// SPDX-License-Identifier: Apache-2.0
// Mode F0: Whole-Stage E5 JIT Direct-to-Bitmask Filter Kernel Emitter & Shared Expr/Load Codegen.
// Supports FLAT, FIXED_COMP_REF (SMEM cache <=12 cols + direct L1/global slow path for c >= 12),
// DictCodeU32, INT128/DECIMAL(38,s), SIP Bloom pushdown, 1024-row tiles, RLE/CONST fast-path,
// portable CUDA/ROCm wave-ballot packing, and fused per-CTA popcount accumulation.

#include "fused_filter_jit.hpp"
#include "fused_agg_nkey.hpp"

#include "expr/expr_cast_spec.hpp"
#include "expr/expr_row_errors.hpp"

#include <algorithm>
#include <string>

namespace tenzza::jit::detail {

using std::string;
using std::to_string;

namespace {
constexpr const char *kScalarCTypes[13] = {
    "signed char", "short", "int", "Int", "Byte", "unsigned short",
    "unsigned int", "Word", "float", "double", "Byte", nullptr, "Wide"
};
bool IsScalarEmitDType(uint8_t dt) { return dt <= TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I128; }
bool EmitOneExprInstr(const FusedExprInstrIR &ins, size_t idx, const string names[3],
                      const int sdts[3], uint8_t use, const string &prefix, const string &indent,
                      ExprEmitFlags &flags, string &code_out, string &rname_out) {
    const uint8_t op = ins.opcode, dt = ins.result_type;
    if (!IsScalarEmitDType(dt) || ins.dst_reg >= kFusedMaxExprRegs) return false;
    const bool is_wide = (dt == TENZZA_DTYPE_I128);
    if (is_wide) flags.wide = true;
    const string type = kScalarCTypes[dt], code = to_string(op);
    const bool is_flt = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
    string vals[3], valid, failed;
    for (unsigned p = 0u; p < 3u; ++p) {
        if ((use & (1u << p)) == 0u) continue;
        if (names[p].empty()) return false;
        vals[p] = names[p] + ".value";
        if (!valid.empty()) { valid += " && "; failed += " || "; }
        valid += names[p] + ".valid"; failed += names[p] + ".failed";
    }
    const string &left = vals[0], &right = vals[1], &first = names[0], &second = names[1];
    const string cmp = "compare(" + left + "," + right + ")";
    const string cslot = "d_consts[" + to_string(ins.const_slot) + "]";
    const string null_v = "missing<" + type + ">()", fail_v = "missing<" + type + ">(true)";
    auto mk_good = [&](const string &v) { return "good(static_cast<" + type + ">(" + v + "))"; };
    auto opt_arg = [&](int cap) -> string {
        if (use == 1u) return "Int(" + cslot + ")";
        if (cap && expr::IsUnsignedIntDType(static_cast<uint8_t>(sdts[1])))
            return "Int(" + right + ">" + to_string(cap) + " ? " + to_string(cap) + ":" + right + ")";
        return "Int(" + right + ")";
    };
    string rhs; bool strict = (use != 0u);
    switch (op) {
    case TENZZA_EOP_COLUMN: {
        const string cid = to_string(ins.unified_col_idx);
        rhs = "Cell<" + type + ">{c" + cid + "_v,c" + cid + "_ok,false}";
        break;
    }
    case TENZZA_EOP_CONSTANT:
        if ((ins.flags & 1u) != 0u) rhs = null_v;
        else if (is_wide) {
            flags.wide = true;
            rhs = "good(Wide((Bits(d_consts[" + to_string(uint32_t(ins.const_slot) + 1u) +
                  "])<<64u)|Bits(" + cslot + ")))";
        } else if (is_flt) {
            flags.float_bits = true;
            rhs = mk_good((dt == TENZZA_DTYPE_F32 ? "asFloat(" : "asDouble(") + cslot + ")");
        } else {
            rhs = mk_good(dt == TENZZA_DTYPE_BOOL ? (cslot + "!=0ULL") : cslot);
        }
        break;
    case TENZZA_EOP_REFERENCE: rhs = first; break;
    case TENZZA_EOP_CASE_WHEN:
        strict = false; failed = first + ".failed";
        rhs = "(" + first + ".valid && " + left + ") ? " + second + " : " + names[2];
        break;
    case TENZZA_EOP_COALESCE:
        strict = false; failed = first + ".failed";
        rhs = first + ".valid ? " + first + " : " + second;
        break;
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR: {
        strict = false; const bool is_or = (op == TENZZA_EOP_OR); const string t = is_or ? "" : "!";
        rhs = "(" + first + ".valid && " + t + left + ") || (" + second + ".valid && " + t + right +
              ") ? " + mk_good(is_or ? "1" : "0") + " : (" + valid + " ? " + mk_good(is_or ? "0" : "1") + ":" + null_v + ")";
        break;
    }
    case TENZZA_EOP_NOT: rhs = mk_good("!" + left); break;
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
        strict = false; rhs = mk_good(string(op == TENZZA_EOP_IS_NULL ? "!" : "") + first + ".valid"); break;
    case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
        strict = false;
        rhs = mk_good(string(op >= TENZZA_EOP_IS_NOT_TRUE ? "!(" : "(") + first + ".valid && " +
                      (op == TENZZA_EOP_IS_FALSE || op == TENZZA_EOP_IS_NOT_FALSE ? "!" : "") + left + ")");
        break;
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        strict = false; flags.compare = true;
        rhs = mk_good(string(op == TENZZA_EOP_IS_DISTINCT_FROM ? "!(" : "(") + first + ".valid==" + second +
                      ".valid && (!" + first + ".valid || " + cmp + "==0))");
        break;
    case TENZZA_EOP_NULLIF:
        strict = false; flags.compare = true;
        rhs = "(" + valid + " && " + cmp + "==0) ? " + null_v + " : " + first; break;
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
        strict = false; flags.compare = true;
        rhs = "(!" + first + ".valid || (" + second + ".valid && " + cmp + (op == TENZZA_EOP_GREATEST ? "<0" : ">0") + ")) ? " + second + " : " + first;
        break;
    case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
        static constexpr const char *kT[6] = {"==0", "!=0", "<0", "<=0", ">0", ">=0"};
        flags.compare = true;
        rhs = mk_good(cmp + kT[op - TENZZA_EOP_EQUAL]); break;
    }
    case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE: case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
        if (is_flt) {
            if (op == TENZZA_EOP_DIVIDE) { flags.canonical = true; flags.float_bits = true; rhs = mk_good("canonical(" + type + "(double(" + left + "))/" + type + "(double(" + right + ")))"); }
            else if (op == TENZZA_EOP_MOD || op == TENZZA_EOP_INT_DIV)
                rhs = right + "==0 ? " + null_v + " : " + mk_good(string(dt == TENZZA_DTYPE_F32 ? "fmodf(" : "fmod(") + left + "," + right + ")");
            else rhs = mk_good(left + (op == TENZZA_EOP_ADD ? "+" : op == TENZZA_EOP_SUBTRACT ? "-" : "*") + right);
        } else if (is_wide) {
            flags.decimal = true; flags.wide = true; flags.limits = true;
            if (op == TENZZA_EOP_ADD || op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_MULTIPLY) {
                rhs = "fixed<Wide>(" + code + "," + left + "," + right + ",0,0)";
            } else {
                rhs = "int128DivMod(" + left + "," + right + "," +
                      string(op == TENZZA_EOP_MOD ? "true" : "false") + ")";
            }
        } else {
            flags.int_arith = true; flags.limits = true;
            rhs = "arithmetic<" + type + "," + code + ">(" + left + "," + right + ")";
        }
        break;
    case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV:
    case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB:
    case TENZZA_EOP_DECIMAL128_MUL: case TENZZA_EOP_DECIMAL128_DIV: {
        flags.decimal = true; flags.wide = true; flags.limits = true;
        const bool is_div = (op == TENZZA_EOP_DECIMAL_DIV || op == TENZZA_EOP_DECIMAL128_DIV);
        const bool is_d128_op = (op >= TENZZA_EOP_DECIMAL128_ADD && op <= TENZZA_EOP_DECIMAL128_MUL) ||
                                (op == TENZZA_EOP_DECIMAL128_DIV);
        const int act = is_div ? 6
                               : (3 + int(op - (is_d128_op ? TENZZA_EOP_DECIMAL128_ADD
                                                           : TENZZA_EOP_DECIMAL_ADD)));
        const int w = is_wide
                          ? (ins.aux_u8 ? int(ins.aux_u8) : 38)
                          : expr::ResolveDecimalWidth(ins.aux_u8, is_div ? 0LL : ins.meta_i64,
                                                      dt == TENZZA_DTYPE_I32 ? 9 : 18);
        if (w > 38) return false;
        const int64_t sh = is_div ? std::clamp<int64_t>(ins.meta_i64, -39LL, 39LL) : 0LL;
        rhs = "fixed<" + type + ">(" + to_string(act) + ",Wide(" + left + "),Wide(" + right +
              ")," + to_string(w) + "," + to_string(sh) + ")";
        break;
    }
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC: {
        flags.decimal = true; flags.wide = true; flags.limits = true;
        int w = ins.aux_u8 ? int(ins.aux_u8)
                           : (is_wide ? 38 : (dt == TENZZA_DTYPE_I16 ? 4 : dt == TENZZA_DTYPE_I32 ? 9 : 18));
        const int max_w = is_wide ? 38 : 18;
        if (w > max_w) w = max_w;
        rhs = "quantize<" + type + ">(Wide(" + left + ")," + opt_arg(64) + "," + to_string(w) + "," +
              to_string(uint32_t(ins.meta_u64)) + "u," + to_string(uint32_t(ins.meta_u64 >> 32u)) + "u," +
              (op == TENZZA_EOP_DECIMAL_ROUND ? "true" : "false") + ")";
        break;
    }
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_TRY_CAST:
        if ((ins.flags & expr::cast::kLogicalCast) != 0u) {
            if (is_wide || sdts[0] == TENZZA_DTYPE_I128) return false;
            flags.casts = true; flags.logical_casts = true; flags.limits = true;
            rhs = "convertLogical<" + type + ">(" + left + "," + to_string(ins.meta_u64) + "ULL," +
                  to_string(sdts[0]) + "," + to_string(dt) + "," + (op == TENZZA_EOP_TRY_CAST ? "true" : "false") + ")";
        } else if (dt == TENZZA_DTYPE_BOOL) {
            rhs = mk_good(left + "!=0");
        } else if (is_wide) {
            if (expr::IsFloatDType(static_cast<uint8_t>(sdts[0]))) return false;
            flags.wide = true;
            rhs = mk_good(left);
        } else if (sdts[0] == TENZZA_DTYPE_I128) {
            flags.wide = true;
            if (is_flt) {
                rhs = mk_good("wideToDouble(" + left + ")");
            } else {
                flags.limits = true;
                rhs = "(" + left + "<lower<" + type + ">() || " + left + ">Wide(upper<" + type + ">())) ? " +
                      (op == TENZZA_EOP_CAST ? fail_v : null_v) + " : " + mk_good(left);
            }
        } else {
            flags.casts = true; flags.limits = true;
            rhs = "convert<" + type + ">(" + left + (op == TENZZA_EOP_CAST ? ",true)" : ",false)");
        }
        break;
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
        if (is_flt) rhs = mk_good(op == TENZZA_EOP_NEG ? ("-" + left) : (string(dt == TENZZA_DTYPE_F32 ? "fabsf(" : "fabs(") + left + ")"));
        else if (expr::IsUnsignedIntDType(dt)) { if (op == TENZZA_EOP_NEG) return false; rhs = first; }
        else if (is_wide) {
            flags.wide = true;
            rhs = left + "==Wide(Bits(1)<<127) ? " + fail_v + " : " +
                  mk_good(op == TENZZA_EOP_NEG ? ("-" + left) : ("(" + left + "<0 ? -" + left + ":" + left + ")"));
        } else {
            flags.limits = true;
            rhs = left + "==lower<" + type + ">() ? " + fail_v + " : " +
                  mk_good(op == TENZZA_EOP_NEG ? ("-" + left) : ("(" + left + "<0 ? -" + left + ":" + left + ")"));
        }
        break;
    case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC: case TENZZA_EOP_SQRT:
    case TENZZA_EOP_POW: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP: {
        static constexpr const char *kFns[10] = {"floor","ceil","trunc","","","sqrt","pow","log","log10","exp"};
        string fn = kFns[op - TENZZA_EOP_FLOOR]; if (dt == TENZZA_DTYPE_F32) fn += "f";
        rhs = is_flt ? mk_good(fn + "(" + left + (op == TENZZA_EOP_POW ? ("," + right) : "") + ")") : first;
        if (op == TENZZA_EOP_SQRT) rhs = left + "<0 ? " + fail_v + " : " + rhs;
        if (op == TENZZA_EOP_LN || op == TENZZA_EOP_LOG10) rhs = left + "<=0 ? " + fail_v + " : " + rhs;
        break;
    }
    case TENZZA_EOP_SIGN: rhs = mk_good("(" + left + ">0)-(" + left + "<0)"); break;
    case TENZZA_EOP_ROUND: flags.rounding = true; rhs = mk_good("roundedValue(" + left + "," + opt_arg(400) + ")"); break;
    case TENZZA_EOP_BIT_AND: rhs = mk_good("(" + left + "&" + right + ")"); break;
    case TENZZA_EOP_BIT_OR:  rhs = mk_good("(" + left + "|" + right + ")"); break;
    case TENZZA_EOP_BIT_XOR: rhs = mk_good("(" + left + "^" + right + ")"); break;
    case TENZZA_EOP_BIT_NOT: rhs = mk_good("~" + left); break;
    case TENZZA_EOP_BIT_SHL:
    case TENZZA_EOP_BIT_SHR: {
        const string past = "Word(" + right + ")>=8u*sizeof(" + type + ")";
        if (op == TENZZA_EOP_BIT_SHL) flags.limits = true;
        rhs = (op == TENZZA_EOP_BIT_SHR)
                  ? mk_good(past + " ? 0 : (" + left + ">>" + right + ")")
                  : ("(" + left + "<0 || " + right + "<0) ? " + fail_v + " : !" + left + " ? " + first +
                     " : (" + past + " || Word(" + left + ")>(upper<" + type + ">()>>" + right + ")) ? " + fail_v +
                     " : " + mk_good("Word(" + left + ")<<" + right));
        break;
    }
    case TENZZA_EOP_EPOCH_MS:
        if (!expr::IsUnsignedIntDType(static_cast<uint8_t>(sdts[0]))) flags.magnitude = true;
        rhs = (expr::IsUnsignedIntDType(static_cast<uint8_t>(sdts[0])) ? "Word(" : "magnitude(") + left +
              ")>9223372036854775ULL ? " + fail_v + " : " + mk_good("Int(" + left + ")*1000LL");
        break;
    case TENZZA_EOP_MAKE_DATE:
        flags.calendar = true; rhs = "makeDate<" + type + ">(" + left + "," + right + "," + vals[2] + ")";
        if (sdts[0] == TENZZA_DTYPE_U64) rhs = left + ">6000000ULL ? " + fail_v + " : " + rhs;
        break;
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        flags.calendar = true; rhs = "temporal<" + type + ">(" + code + "," + left + "," + opt_arg(0) + ")";
        if (sdts[1] == TENZZA_DTYPE_U64) rhs = right + ">9223372036854775807ULL ? " + fail_v + " : " + rhs;
        break;
    default:
        if (!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
            !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) return false;
        flags.calendar = true; rhs = "temporal<" + type + ">(" + code + "," + left + ")";
        break;
    }
    if (strict) rhs = "(" + valid + ") ? (" + rhs + ") : " + null_v;
    if (!failed.empty()) rhs = "depend((" + rhs + "),(" + failed + "))";
    rname_out = prefix + "_r" + to_string(idx);
    code_out += indent + "const auto " + rname_out + " = " + rhs + ";\n";
    return true;
}

uint8_t ScalarDTypeByteWidth(uint8_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: return 1u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
    case TENZZA_DTYPE_I128: return 16u;
    default: return 8u;
    }
}

bool IsSafeWideningRawCast(uint8_t src_dt, uint8_t dst_dt) {
    if (src_dt == dst_dt || dst_dt == TENZZA_DTYPE_BOOL) return true;
    if (dst_dt == TENZZA_DTYPE_I128) return !expr::IsFloatDType(src_dt);
    if (src_dt == TENZZA_DTYPE_I128) return dst_dt == TENZZA_DTYPE_F32 || dst_dt == TENZZA_DTYPE_F64;
    if (dst_dt == TENZZA_DTYPE_F64) return true;
    if (dst_dt == TENZZA_DTYPE_F32) return src_dt != TENZZA_DTYPE_F64;
    if (src_dt == TENZZA_DTYPE_BOOL) return expr::IsIntegerDType(dst_dt);
    if (!expr::IsIntegerDType(src_dt) || !expr::IsIntegerDType(dst_dt)) return false;
    const uint8_t sw = ScalarDTypeByteWidth(src_dt);
    const uint8_t dw = ScalarDTypeByteWidth(dst_dt);
    const bool ss = expr::IsSignedIntDType(src_dt);
    const bool ds = expr::IsSignedIntDType(dst_dt);
    return (ss == ds) ? (sw <= dw) : (!ss && ds && sw < dw);
}

bool IsNonThrowingFusedInstr(const FusedExprInstrIR &ins, int src0_dt) {
    const uint8_t op = ins.opcode, dt = ins.result_type;
    const bool is_flt = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
    switch (op) {
    case TENZZA_EOP_COLUMN: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_CASE_WHEN: case TENZZA_EOP_COALESCE:
    case TENZZA_EOP_AND: case TENZZA_EOP_OR: case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
    case TENZZA_EOP_NULLIF: case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST:
    case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_POW: case TENZZA_EOP_EXP: case TENZZA_EOP_SIGN: case TENZZA_EOP_ROUND:
    case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR:
    case TENZZA_EOP_BIT_NOT: case TENZZA_EOP_BIT_SHR:
        return true;
    case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE: case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
        return is_flt;
    case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
        return is_flt || (op == TENZZA_EOP_ABS && expr::IsUnsignedIntDType(dt));
    case TENZZA_EOP_TRY_CAST:
        return (ins.flags & expr::cast::kLogicalCast) == 0u;
    case TENZZA_EOP_CAST:
        return (ins.flags & expr::cast::kLogicalCast) == 0u && src0_dt >= 0 &&
               IsSafeWideningRawCast(static_cast<uint8_t>(src0_dt), dt);
    default:
        return (op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) ||
               (op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE);
    }
}

uint32_t StructuralColLoadCost(const FusedColDesc &cd) {
    uint32_t cost = 16u;
    if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
        const uint8_t em = (cd.comp_enc_mask == 0u) ? kFusedCompEncAll : cd.comp_enc_mask;
        if (em == kFusedCompEncConst) cost = 4u;
        else if ((em & ~(kFusedCompEncConst | kFusedCompEncUncomp)) == 0u) cost = 16u;
        else if ((em & kFusedCompEncRle) != 0u) cost = 60u;
        else if (cd.has_delta_for != 0u) cost = 18u;
        else cost = 24u;
        if (cd.comp_slot >= kFusedSmemCompCap) cost += 40u;
    } else if (cd.storage_kind == FusedColStorageKind::DictCodeU32) {
        cost = 16u;
    } else {
        const uint8_t w = (cd.fixed_width != 0u) ? cd.fixed_width : ScalarDTypeByteWidth(cd.dtype);
        cost = (w <= 1u) ? 10u : (w == 2u ? 12u : (w == 4u ? 16u : (w == 8u ? 22u : 32u)));
    }
    if (cd.has_nulls != 0u) cost += 2u;
    return cost;
}

uint32_t StructuralOpCost(uint8_t op) {
    switch (op) {
    case TENZZA_EOP_COLUMN: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_REFERENCE: return 0u;
    case TENZZA_EOP_EQUAL: case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE: case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST: return 2u;
    case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_AND: return 4u;
    case TENZZA_EOP_NOT: return 5u;
    case TENZZA_EOP_OR: return 6u;
    case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM: return 8u;
    default: return 8u;
    }
}

struct FusedSsaNode {
    int dep[3] = {-1, -1, -1};
    int dep_dt[3] = {-1, -1, -1};
    uint8_t use = 0u;
};

struct FusedBitsetDesc {
    bool active = false;
    int lhs_idx = -1;
    uint8_t lhs_dt = 0u;
    bool is_not = false;
    std::vector<uint32_t> slots;
};

bool BuildFusedSsaGraph(const FusedExprIR &expr, std::vector<FusedSsaNode> &nodes, int &root_idx) {
    const size_t n_ins = expr.instructions.size();
    nodes.assign(n_ins, FusedSsaNode{});
    int last_def[kFusedMaxExprRegs], last_dt[kFusedMaxExprRegs];
    for (uint32_t r = 0u; r < kFusedMaxExprRegs; ++r) { last_def[r] = -1; last_dt[r] = -1; }
    for (size_t idx = 0u; idx < n_ins; ++idx) {
        const auto &ins = expr.instructions[idx];
        if (!IsScalarEmitDType(ins.result_type) || ins.dst_reg >= kFusedMaxExprRegs) return false;
        const uint8_t use = expr::RegisterOperands(ins.opcode, ins.src1_reg, ins.aux_u8);
        const uint8_t ops[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
        nodes[idx].use = use;
        for (unsigned p = 0u; p < 3u; ++p) {
            if ((use & (1u << p)) == 0u) continue;
            if (ops[p] >= kFusedMaxExprRegs || last_def[ops[p]] < 0) return false;
            nodes[idx].dep[p] = last_def[ops[p]];
            nodes[idx].dep_dt[p] = last_dt[ops[p]];
        }
        last_def[ins.dst_reg] = int(idx);
        last_dt[ins.dst_reg] = int(ins.result_type);
    }
    root_idx = (expr.output_reg < kFusedMaxExprRegs) ? last_def[expr.output_reg] : -1;
    return root_idx >= 0;
}

bool IsBitsetIntDType(uint8_t dt) {
    return expr::IsIntegerDType(dt) && dt != TENZZA_DTYPE_I128;
}

int UnwrapRefNode(const FusedExprIR &expr, const std::vector<FusedSsaNode> &nodes, int idx) {
    int depth = 0;
    while (idx >= 0 && expr.instructions[size_t(idx)].opcode == TENZZA_EOP_REFERENCE && depth < 64) {
        idx = nodes[size_t(idx)].dep[0];
        ++depth;
    }
    return idx;
}

std::vector<FusedBitsetDesc> AnalyzeFusedInBitsets(const FusedExprIR &expr,
                                                   const std::vector<FusedSsaNode> &nodes) {
    const size_t n_ins = expr.instructions.size();
    std::vector<FusedBitsetDesc> desc(n_ins);
    for (size_t i = 0u; i < n_ins; ++i) {
        const auto &ins = expr.instructions[i];
        const auto &nd = nodes[i];
        if (ins.opcode == TENZZA_EOP_REFERENCE && nd.dep[0] >= 0) {
            desc[i] = desc[size_t(nd.dep[0])];
            continue;
        }
        if ((ins.opcode == TENZZA_EOP_EQUAL || ins.opcode == TENZZA_EOP_NOT_EQUAL) &&
            nd.dep[0] >= 0 && nd.dep[1] >= 0) {
            const int d0 = UnwrapRefNode(expr, nodes, nd.dep[0]);
            const int d1 = UnwrapRefNode(expr, nodes, nd.dep[1]);
            if (d0 < 0 || d1 < 0) continue;
            const auto &i0 = expr.instructions[size_t(d0)];
            const auto &i1 = expr.instructions[size_t(d1)];
            const bool c0 = (i0.opcode == TENZZA_EOP_CONSTANT && (i0.flags & 1u) == 0u);
            const bool c1 = (i1.opcode == TENZZA_EOP_CONSTANT && (i1.flags & 1u) == 0u);
            if (c0 != c1) {
                const int lhs = c0 ? d1 : d0;
                const auto &cins = c0 ? i0 : i1;
                const uint8_t ldt = expr.instructions[size_t(lhs)].result_type;
                if (IsBitsetIntDType(ldt) && cins.result_type == ldt) {
                    desc[i].active = true;
                    desc[i].lhs_idx = lhs;
                    desc[i].lhs_dt = ldt;
                    desc[i].is_not = (ins.opcode == TENZZA_EOP_NOT_EQUAL);
                    desc[i].slots.push_back(cins.const_slot);
                }
            }
            continue;
        }
        if ((ins.opcode == TENZZA_EOP_OR || ins.opcode == TENZZA_EOP_AND) &&
            nd.dep[0] >= 0 && nd.dep[1] >= 0) {
            const bool want_not = (ins.opcode == TENZZA_EOP_AND);
            const auto &b0 = desc[size_t(nd.dep[0])];
            const auto &b1 = desc[size_t(nd.dep[1])];
            if (b0.active && b1.active && b0.lhs_idx == b1.lhs_idx && b0.lhs_dt == b1.lhs_dt &&
                b0.is_not == want_not && b1.is_not == want_not) {
                std::vector<uint32_t> merged = b0.slots;
                for (uint32_t sl : b1.slots) {
                    if (std::find(merged.begin(), merged.end(), sl) == merged.end()) {
                        merged.push_back(sl);
                    }
                }
                if (merged.size() <= 64u) {
                    desc[i].active = true;
                    desc[i].lhs_idx = b0.lhs_idx;
                    desc[i].lhs_dt = b0.lhs_dt;
                    desc[i].is_not = want_not;
                    desc[i].slots = std::move(merged);
                }
            }
            continue;
        }
        if (ins.opcode == TENZZA_EOP_NOT && nd.dep[0] >= 0) {
            const auto &b0 = desc[size_t(nd.dep[0])];
            if (b0.active) {
                desc[i] = b0;
                desc[i].is_not = !b0.is_not;
            }
        }
    }
    return desc;
}

void EmitFusedInBitsetEval(const string &lhs_name, uint8_t lhs_dt, bool is_not,
                           const std::vector<uint32_t> &slots, const string &bs_var,
                           const string &res_var, const string &indent, string *hoist_out,
                           string &code_out) {
    const bool is_u = expr::IsUnsignedIntDType(lhs_dt);
    const string ltype = kScalarCTypes[lhs_dt];
    const string k_str = to_string(slots.size());
    const string h_ind = (hoist_out != nullptr) ? "    " : indent;
    string decl = h_ind + "const Word " + bs_var + "_v[" + k_str + "] = {";
    for (size_t i = 0u; i < slots.size(); ++i) {
        if (i > 0u) decl += ",";
        const string c = "static_cast<" + ltype + ">(d_consts[" + to_string(slots[i]) + "])";
        decl += is_u ? ("Word(" + c + ")") : ("Word(Int(" + c + "))");
    }
    decl += "};\n" + h_ind + "const InBitset64 " + bs_var + " = " +
            (is_u ? "buildInBitsetU(" : "buildInBitsetS(") + bs_var + "_v," + k_str + "u);\n";
    if (hoist_out != nullptr) *hoist_out += decl;
    else code_out += decl;

    const string val_expr = is_u ? ("Word(" + lhs_name + ".value)") : ("Word(Int(" + lhs_name + ".value))");
    code_out += indent + "bool " + res_var + "_m = false;\n" +
                indent + "if (" + lhs_name + ".valid) {\n" +
                indent + "    const Word " + res_var + "_uv = " + val_expr + ";\n" +
                indent + "    if (" + bs_var + ".fast) " + res_var + "_m = evalInBitset64(" + bs_var + "," + res_var + "_uv);\n" +
                indent + "    else {\n#pragma unroll 1\n" +
                indent + "        for (uint32_t _bi = 0u; _bi < " + k_str + "u; ++_bi) { if (" + res_var + "_uv == " + bs_var + "_v[_bi]) { " + res_var + "_m = true; break; } }\n" +
                indent + "    }\n" +
                indent + "}\n" +
                indent + "const Cell<Byte> " + res_var + " = depend(" + lhs_name + ".valid ? good(static_cast<Byte>(" +
                (is_not ? "!" : "") + res_var + "_m)) : missing<Byte>()," + lhs_name + ".failed);\n";
}

bool EmitExprCodeImpl(const FusedExprIR &expr, const string &prefix, const string &indent,
                      ExprEmitFlags &flags, string *hoist_out, string &code_out,
                      string &res_var_out) {
    const size_t n_ins = expr.instructions.size();
    std::vector<FusedSsaNode> nodes;
    int root_idx = -1;
    if (!BuildFusedSsaGraph(expr, nodes, root_idx)) return false;
    const auto bs_desc = AnalyzeFusedInBitsets(expr, nodes);

    std::vector<uint8_t> needed(n_ins, 0u), use_bs(n_ins, 0u);
    std::vector<int> stk(1u, root_idx);
    needed[size_t(root_idx)] = 1u;
    while (!stk.empty()) {
        const int cur = stk.back();
        stk.pop_back();
        const auto &bd = bs_desc[size_t(cur)];
        if (bd.active && bd.slots.size() >= 2u) {
            use_bs[size_t(cur)] = 1u;
            if (!needed[size_t(bd.lhs_idx)]) {
                needed[size_t(bd.lhs_idx)] = 1u;
                stk.push_back(bd.lhs_idx);
            }
            continue;
        }
        const auto &nd = nodes[size_t(cur)];
        for (unsigned p = 0u; p < 3u; ++p) {
            if ((nd.use & (1u << p)) != 0u && nd.dep[p] >= 0 && !needed[size_t(nd.dep[p])]) {
                needed[size_t(nd.dep[p])] = 1u;
                stk.push_back(nd.dep[p]);
            }
        }
    }

    std::vector<string> ssa_name(n_ins);
    for (size_t idx = 0u; idx < n_ins; ++idx) {
        if (!needed[idx]) continue;
        if (use_bs[idx]) {
            const auto &bd = bs_desc[idx];
            ssa_name[idx] = prefix + "_r" + to_string(idx);
            EmitFusedInBitsetEval(ssa_name[size_t(bd.lhs_idx)], bd.lhs_dt, bd.is_not, bd.slots,
                                  prefix + "_bs" + to_string(idx), ssa_name[idx], indent,
                                  hoist_out, code_out);
            continue;
        }
        const auto &nd = nodes[idx];
        string names[3];
        for (unsigned p = 0u; p < 3u; ++p) {
            if ((nd.use & (1u << p)) != 0u) names[p] = ssa_name[size_t(nd.dep[p])];
        }
        if (!EmitOneExprInstr(expr.instructions[idx], idx, names, nd.dep_dt, nd.use, prefix,
                              indent, flags, code_out, ssa_name[idx])) {
            return false;
        }
    }
    res_var_out = ssa_name[size_t(root_idx)];
    return !res_var_out.empty();
}

bool EmitLazyAndFilterImpl(const FusedAggStructuralIR &ir, const string &prefix,
                           const string &indent, ExprEmitFlags &flags,
                           std::vector<bool> &col_loaded, string *hoist_out, string &body,
                           bool set_pred_on_pass) {
    const auto &expr = ir.filter_expr;
    const size_t n_ins = expr.instructions.size();
    auto emit_eager = [&]() -> bool {
        for (uint32_t c = 0u; c < ir.num_cols; ++c) {
            if (ir.cols[c].is_filter_col == 0u || col_loaded[c]) continue;
            EmitColumnLoad(ir.cols[c], c, indent, body, /*force_const_tile=*/false);
            if (ir.cols[c].storage_kind == FusedColStorageKind::CompressedFixed) {
                body += indent + "if (local_aborted) break;\n";
            }
            col_loaded[c] = true;
        }
        string fres;
        if (!EmitExprCodeImpl(expr, prefix, indent, flags, hoist_out, body, fres)) return false;
        body += indent + "if (" + fres + ".failed) { local_ovf = true; local_aborted = true; break; }\n";
        if (set_pred_on_pass) {
            body += indent + "if (" + fres + ".valid && " + fres + ".value != 0u) pred = 1;\n";
        } else {
            body += indent + "if (!" + fres + ".valid || !" + fres + ".value) break;\n";
        }
        return true;
    };

    if (!expr.active || n_ins == 0u) return emit_eager();

    std::vector<FusedSsaNode> nodes;
    int root_idx = -1;
    if (!BuildFusedSsaGraph(expr, nodes, root_idx)) return false;
    const auto bs_desc = AnalyzeFusedInBitsets(expr, nodes);

    std::vector<int> clause_roots;
    auto split_and = [&](auto &&self, int node, int depth) -> void {
        node = UnwrapRefNode(expr, nodes, node);
        if (node < 0) return;
        if (expr.instructions[size_t(node)].opcode == TENZZA_EOP_AND && depth < 64) {
            self(self, nodes[size_t(node)].dep[0], depth + 1);
            self(self, nodes[size_t(node)].dep[1], depth + 1);
            return;
        }
        if (std::find(clause_roots.begin(), clause_roots.end(), node) == clause_roots.end()) {
            clause_roots.push_back(node);
        }
    };
    split_and(split_and, root_idx, 0);
    if (clause_roots.size() < 2u) return emit_eager();

    // Group sibling NOT_EQUAL / NOT-IN clauses on the same integer SSA lhs so NOT IN never
    // branch-splits into separate clauses.
    struct ClauseInfo {
        int root = -1;
        bool is_grouped_notin = false;
        int bs_lhs = -1;
        uint8_t bs_dt = 0u;
        std::vector<uint32_t> bs_slots;
        std::vector<size_t> deps;
        std::vector<uint8_t> dep_use_bs;
        std::vector<uint32_t> cols;
        uint32_t expr_cost = 0u;
        bool is_simple_range = false;
    };
    std::vector<ClauseInfo> clauses;
    std::vector<uint8_t> consumed_cr(clause_roots.size(), 0u);
    for (size_t k = 0u; k < clause_roots.size(); ++k) {
        if (consumed_cr[k]) continue;
        const int cr = clause_roots[k];
        if (cr < 0 || expr.instructions[size_t(cr)].result_type != TENZZA_DTYPE_BOOL) return emit_eager();
        const auto &bd = bs_desc[size_t(cr)];
        if (bd.active && bd.is_not) {
            std::vector<uint32_t> merged = bd.slots;
            std::vector<size_t> members(1u, k);
            for (size_t j = k + 1u; j < clause_roots.size(); ++j) {
                if (consumed_cr[j]) continue;
                const auto &bd2 = bs_desc[size_t(clause_roots[j])];
                if (bd2.active && bd2.is_not && bd2.lhs_idx == bd.lhs_idx && bd2.lhs_dt == bd.lhs_dt) {
                    std::vector<uint32_t> next = merged;
                    for (uint32_t sl : bd2.slots) {
                        if (std::find(next.begin(), next.end(), sl) == next.end()) next.push_back(sl);
                    }
                    if (next.size() <= 64u) {
                        merged = std::move(next);
                        members.push_back(j);
                    }
                }
            }
            if (members.size() >= 2u || merged.size() >= 2u) {
                for (size_t m : members) consumed_cr[m] = 1u;
                ClauseInfo ci;
                ci.is_grouped_notin = true;
                ci.bs_lhs = bd.lhs_idx;
                ci.bs_dt = bd.lhs_dt;
                ci.bs_slots = std::move(merged);
                clauses.push_back(std::move(ci));
                continue;
            }
        }
        consumed_cr[k] = 1u;
        ClauseInfo ci;
        ci.root = cr;
        clauses.push_back(std::move(ci));
    }

    if (clauses.size() < 2u && !clauses.empty() && !clauses[0].is_grouped_notin) {
        return emit_eager();
    }

    std::vector<uint32_t> col_range_cnt(ir.num_cols, 0u);
    for (size_t k = 0u; k < clauses.size(); ++k) {
        const int walk_root = clauses[k].is_grouped_notin ? clauses[k].bs_lhs : clauses[k].root;
        std::vector<uint8_t> seen(n_ins, 0u), local_bs(n_ins, 0u);
        std::vector<int> stk(1u, walk_root);
        seen[size_t(walk_root)] = 1u;
        while (!stk.empty()) {
            const int cur = stk.back();
            stk.pop_back();
            const auto &ins = expr.instructions[size_t(cur)];
            const auto &nd = nodes[size_t(cur)];
            if (!IsNonThrowingFusedInstr(ins, nd.dep_dt[0])) return emit_eager();
            clauses[k].deps.push_back(size_t(cur));
            if (ins.opcode == TENZZA_EOP_COLUMN) {
                if (ins.unified_col_idx >= ir.num_cols) return false;
                clauses[k].cols.push_back(ins.unified_col_idx);
            }
            const auto &bd = bs_desc[size_t(cur)];
            if (!clauses[k].is_grouped_notin && bd.active && bd.slots.size() >= 2u) {
                local_bs[size_t(cur)] = 1u;
                if (!seen[size_t(bd.lhs_idx)]) {
                    seen[size_t(bd.lhs_idx)] = 1u;
                    stk.push_back(bd.lhs_idx);
                }
                continue;
            }
            for (unsigned p = 0u; p < 3u; ++p) {
                if (nd.dep[p] >= 0 && !seen[size_t(nd.dep[p])]) {
                    seen[size_t(nd.dep[p])] = 1u;
                    stk.push_back(nd.dep[p]);
                }
            }
        }
        std::sort(clauses[k].deps.begin(), clauses[k].deps.end());
        clauses[k].dep_use_bs.resize(clauses[k].deps.size(), 0u);
        for (size_t di = 0u; di < clauses[k].deps.size(); ++di) {
            clauses[k].dep_use_bs[di] = local_bs[clauses[k].deps[di]];
        }
        std::sort(clauses[k].cols.begin(), clauses[k].cols.end());
        clauses[k].cols.erase(std::unique(clauses[k].cols.begin(), clauses[k].cols.end()),
                              clauses[k].cols.end());
        uint32_t ec = clauses[k].is_grouped_notin ? 2u : 0u;
        for (size_t di = 0u; di < clauses[k].deps.size(); ++di) {
            ec += clauses[k].dep_use_bs[di] ? 2u : StructuralOpCost(expr.instructions[clauses[k].deps[di]].opcode);
        }
        if (clauses[k].cols.size() > 1u) ec += 50u * uint32_t(clauses[k].cols.size() - 1u);
        clauses[k].expr_cost = ec;
        if (!clauses[k].is_grouped_notin) {
            const uint8_t rop = expr.instructions[size_t(clauses[k].root)].opcode;
            if (clauses[k].cols.size() == 1u &&
                (rop == TENZZA_EOP_LESS_THAN || rop == TENZZA_EOP_LESS_THAN_OR_EQUAL ||
                 rop == TENZZA_EOP_GREATER_THAN || rop == TENZZA_EOP_GREATER_THAN_OR_EQUAL)) {
                clauses[k].is_simple_range = true;
                ++col_range_cnt[clauses[k].cols[0]];
            }
        }
    }

    // Greedy ShapeOrEncodingOnly ordering: zero-new-load clauses first, then cheapest structural cost.
    std::vector<bool> sim_loaded = col_loaded;
    std::vector<uint8_t> picked(clauses.size(), 0u);
    std::vector<size_t> order;
    order.reserve(clauses.size());
    for (size_t step = 0u; step < clauses.size(); ++step) {
        size_t best_k = clauses.size();
        uint32_t best_tier = 2u, best_cost = ~0u;
        for (size_t k = 0u; k < clauses.size(); ++k) {
            if (picked[k]) continue;
            uint32_t new_cols = 0u, load_cost = 0u;
            for (uint32_t ucol : clauses[k].cols) {
                if (!sim_loaded[ucol]) { ++new_cols; load_cost += StructuralColLoadCost(ir.cols[ucol]); }
            }
            uint32_t cost = load_cost + clauses[k].expr_cost;
            if (new_cols > 0u && clauses[k].is_simple_range && col_range_cnt[clauses[k].cols[0]] >= 2u) {
                cost = (cost > 10u) ? (cost - 10u) : 1u;
            }
            const uint32_t tier = (new_cols == 0u) ? 0u : 1u;
            if (tier < best_tier || (tier == best_tier && cost < best_cost)) {
                best_tier = tier; best_cost = cost; best_k = k;
            }
        }
        picked[best_k] = 1u;
        order.push_back(best_k);
        for (uint32_t ucol : clauses[best_k].cols) sim_loaded[ucol] = true;
    }

    std::vector<uint8_t> emitted(n_ins, 0u);
    std::vector<string> ssa_name(n_ins);
    uint32_t grp_bs_seq = 0u;
    for (size_t k : order) {
        for (uint32_t ucol : clauses[k].cols) {
            if (col_loaded[ucol]) continue;
            EmitColumnLoad(ir.cols[ucol], ucol, indent, body, /*force_const_tile=*/false);
            if (ir.cols[ucol].storage_kind == FusedColStorageKind::CompressedFixed) {
                body += indent + "if (local_aborted) break;\n";
            }
            col_loaded[ucol] = true;
        }
        for (size_t di = 0u; di < clauses[k].deps.size(); ++di) {
            const size_t idx = clauses[k].deps[di];
            if (emitted[idx]) continue;
            if (clauses[k].dep_use_bs[di]) {
                const auto &bd = bs_desc[idx];
                ssa_name[idx] = prefix + "_r" + to_string(idx);
                EmitFusedInBitsetEval(ssa_name[size_t(bd.lhs_idx)], bd.lhs_dt, bd.is_not, bd.slots,
                                      prefix + "_bs" + to_string(idx), ssa_name[idx], indent,
                                      hoist_out, body);
                emitted[idx] = 1u;
                continue;
            }
            const auto &nd = nodes[idx];
            string names[3];
            for (unsigned p = 0u; p < 3u; ++p) {
                if ((nd.use & (1u << p)) != 0u) names[p] = ssa_name[size_t(nd.dep[p])];
            }
            if (!EmitOneExprInstr(expr.instructions[idx], idx, names, nd.dep_dt, nd.use,
                                  prefix, indent, flags, body, ssa_name[idx])) {
                return false;
            }
            emitted[idx] = 1u;
        }
        if (clauses[k].is_grouped_notin) {
            const string gid = to_string(grp_bs_seq++);
            const string cres = prefix + "_ni" + gid;
            EmitFusedInBitsetEval(ssa_name[size_t(clauses[k].bs_lhs)], clauses[k].bs_dt, true,
                                  clauses[k].bs_slots, prefix + "_bsg" + gid, cres, indent,
                                  hoist_out, body);
            body += indent + "if (!" + cres + ".valid || !" + cres + ".value) break;\n";
        } else {
            const string &cres = ssa_name[size_t(clauses[k].root)];
            body += indent + "if (!" + cres + ".valid || !" + cres + ".value) break;\n";
        }
    }
    if (set_pred_on_pass) body += indent + "pred = 1;\n";
    return true;
}
} // namespace

bool EmitExprCode(const FusedExprIR &expr, const string &prefix, const string &indent,
                  ExprEmitFlags &flags, string &code_out, string &res_var_out) {
    return EmitExprCodeImpl(expr, prefix, indent, flags, nullptr, code_out, res_var_out);
}

bool EmitLazyAndFilter(const FusedAggStructuralIR &ir, const string &prefix, const string &indent,
                       ExprEmitFlags &flags, std::vector<bool> &col_loaded, string &body,
                       bool set_pred_on_pass) {
    return EmitLazyAndFilterImpl(ir, prefix, indent, flags, col_loaded, nullptr, body,
                                 set_pred_on_pass);
}

void EmitColumnLoad(const FusedColDesc &cd, uint32_t cid, const string &indent, string &body,
                    bool force_const_tile) {
    const string id = to_string(cid), type = kScalarCTypes[cd.dtype];
    if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
        const string cs = to_string(cd.comp_slot);
        if (cd.comp_slot >= kFusedSmemCompCap) {
            // Excess compressed column (c >= 12): direct L1/global read without SMEM CompCache!
            body += indent + "const CompLoadRes c" + id + "_lr = loadCompScalarSlow(&d_cols->d_comp[" + cs + "]," + cs + "u,r,nullptr);\n" +
                    indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true; }\n" +
                    indent + "const bool c" + id + "_ok = (c" + id + "_lr.ok != 0u); (void)c" + id + "_ok; const Word c" + id + "_raw = c" + id + "_lr.val;\n";
        } else if (force_const_tile) {
            const uint8_t em = (cd.comp_enc_mask == 0u) ? kFusedCompEncAll : cd.comp_enc_mask;
            const bool has_rle = (em & kFusedCompEncRle) != 0u;
            body += indent + "const FixedCompSegDesc& c" + id + "_sg = s_comp.segs[" + cs + "];\n" +
                    indent + "const bool c" + id + "_ok = (c" + id + "_sg.encoding != 1 && c" + id + "_sg.valid_kind != 1u); (void)c" + id + "_ok;\n" +
                    indent + "const Word c" + id + "_raw = " +
                    (has_rle ? ("(c" + id + "_sg.encoding == 0) ? Word(c" + id + "_sg.const_val) : s_comp.rle_single[" + cs + "]")
                             : ("Word(c" + id + "_sg.const_val)")) + ";\n";
        } else {
            const uint8_t em = (cd.comp_enc_mask == 0u) ? kFusedCompEncAll : cd.comp_enc_mask;
            string lcall;
            if ((em & ~(kFusedCompEncConst | kFusedCompEncRle)) == 0u && (em & kFusedCompEncRle) != 0u) {
                lcall = "loadCompRleFast(d_cols->d_comp[" + cs + "]," + cs + "u,r,s_comp)";
            } else {
                lcall = "loadCompScalar(d_cols->d_comp[" + cs + "]," + cs + "u,r,s_comp)";
            }
            body += indent + "const CompLoadRes c" + id + "_lr = " + lcall + ";\n" +
                    indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true; }\n" +
                    indent + "const bool c" + id + "_ok = (c" + id + "_lr.ok != 0u); (void)c" + id + "_ok; const Word c" + id + "_raw = c" + id + "_lr.val;\n";
        }
        if (cd.dtype == TENZZA_DTYPE_BOOL) body += indent + "const Byte c" + id + "_v = (c" + id + "_raw != 0ULL) ? 1u : 0u;\n";
        else if (cd.dtype == TENZZA_DTYPE_F32) body += indent + "const float c" + id + "_v = asFloat(c" + id + "_raw);\n";
        else if (cd.dtype == TENZZA_DTYPE_F64) body += indent + "const double c" + id + "_v = asDouble(c" + id + "_raw);\n";
        else body += indent + "const " + type + " c" + id + "_v = static_cast<" + type + ">(c" + id + "_raw);\n";
        return;
    }
    if (cd.storage_kind == FusedColStorageKind::DictCodeU32) {
        body += indent + "const uint32_t c" + id + "_raw = static_cast<const uint32_t*>(d_cols->d_flat[" + id + "].data)[r];\n";
        if (cd.has_nulls != 0u) {
            body += indent + "const bool c" + id + "_ok = (c" + id + "_raw != 0xFFFFFFFFu) && bitValid(static_cast<const Word*>(d_cols->d_flat[" + id + "].valid),r); (void)c" + id + "_ok;\n";
        } else {
            body += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
        }
        body += indent + "const uint32_t c" + id + "_v = c" + id + "_ok ? c" + id + "_raw : 0u;\n";
        return;
    }
    if (cd.has_nulls != 0u) {
        body += indent + "const bool c" + id + "_ok = " +
                (cd.storage_kind == FusedColStorageKind::FlatByteValid
                     ? ("byteValid(static_cast<const Byte*>(d_cols->d_flat[" + id + "].valid),r)")
                     : ("bitValid(static_cast<const Word*>(d_cols->d_flat[" + id + "].valid),r)")) +
                "; (void)c" + id + "_ok;\n";
    } else {
        body += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
    }
    if (cd.dtype == TENZZA_DTYPE_I128) {
        body += indent + "const Wide c" + id + "_v = " +
                (cd.has_nulls ? ("c" + id + "_ok ? loadWideRaw(d_cols->d_flat[" + id + "].data,r) : Wide(0)")
                              : ("loadWideRaw(d_cols->d_flat[" + id + "].data,r)")) + ";\n";
        return;
    }
    string lexpr = (cd.fixed_width != 0u && cd.dtype != TENZZA_DTYPE_F32 && cd.dtype != TENZZA_DTYPE_F64)
                       ? ("static_cast<" + type + ">(readNarrowSigned(d_cols->d_flat[" + id + "].data," + to_string(cd.fixed_width) + ",r))")
                       : (cd.dtype == TENZZA_DTYPE_BOOL
                              ? ("static_cast<Byte>(static_cast<const Byte*>(d_cols->d_flat[" + id + "].data)[r] != 0u)")
                              : ("static_cast<const " + type + "*>(d_cols->d_flat[" + id + "].data)[r]"));
    if (cd.fixed_width != 0u && cd.dtype == TENZZA_DTYPE_BOOL) lexpr = "static_cast<Byte>((" + lexpr + ") != 0)";
    body += indent + "const " + type + " c" + id + "_v = " +
            (cd.has_nulls ? ("c" + id + "_ok ? (" + lexpr + ") : static_cast<" + type + ">(0)") : lexpr) + ";\n";
}

bool EmitModeF0FilterKernel(const FusedAggStructuralIR &ir, const string &entry,
                            ExprEmitFlags &flags, string &ksrc) {
    if (ir.has_filter_prog == 0u || !ir.filter_expr.active) return false;
    const bool has_comp = (ir.num_comp_cols > 0u);
    const bool use_1024 = (ir.num_dfor_slots == 0u);
    const uint32_t sub_tiles = use_1024 ? 4u : 1u;
    const string tile_rows = use_1024 ? "1024ULL" : "256ULL";
    const string abort_mask = use_1024 ? "15u" : "63u";
    bool can_const_tile = (ir.num_cols == ir.num_comp_cols && ir.num_comp_cols <= kFusedSmemCompCap &&
                           ir.has_sip_bloom == 0u);
    if (can_const_tile && ir.num_cols > 0u) {
        for (const auto &c : ir.cols) {
            const uint8_t em = (c.comp_enc_mask == 0u) ? kFusedCompEncAll : c.comp_enc_mask;
            if ((em & (kFusedCompEncConst | kFusedCompEncRle)) == 0u) { can_const_tile = false; break; }
        }
    }

    uint32_t active_cols = 0u, active_comp_cols = 0u;
    bool has_wide_col = false;
    for (uint32_t c = 0u; c < ir.num_cols; ++c) {
        if (ir.cols[c].is_filter_col == 0u) continue;
        ++active_cols;
        if (ir.cols[c].storage_kind == FusedColStorageKind::CompressedFixed) ++active_comp_cols;
        if (ir.cols[c].dtype == TENZZA_DTYPE_I128) has_wide_col = true;
    }
    const int min_blocks = (active_cols > 8u || active_comp_cols > 4u || has_wide_col) ? 2 : 4;

    string body;
    body += "extern \"C\" __global__ __launch_bounds__(256, " + to_string(min_blocks) + ") void " + entry + "(\n"
            "    const KernelCols *__restrict__ d_cols, const Word *__restrict__ d_consts,\n"
            "    const Word *__restrict__ d_in_filter, Word num_rows,\n"
            "    Word *__restrict__ d_dst_bits, Word *__restrict__ d_popcount,\n"
            "    uint32_t *__restrict__ d_flags, const uint32_t *__restrict__ d_abort_flag) {\n";
    if (ir.has_global_filter_bits == 0u) body += "    (void)d_in_filter;\n";
    if (ir.num_cols == 0u) body += "    (void)d_cols;\n";
    if (has_comp) {
        body += "    union SharedArena { CompCache comp; Word pop[256]; };\n"
                "    __shared__ SharedArena s_arena; CompCache& s_comp = s_arena.comp; Word* s_pop = s_arena.pop;\n";
    } else {
        body += "    __shared__ Word s_pop[256];\n";
    }
    if (ir.num_cols > 0u) body += "    __shared__ uint32_t s_wmask[" + to_string(sub_tiles) + "][8];\n";
    body += "    __shared__ uint32_t s_stop; const uint32_t tid = threadIdx.x;\n";
    if (has_comp) body += "    initCompCache(s_comp);\n";
    body += "    if (tid == 0u) s_stop = 0u; __syncthreads();\n"
            "    bool local_ovf = false, local_fb = false, local_aborted = false;\n"
            "    Word local_pop = 0ULL;\n"
            "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, row_begin, row_end);\n";
    if (has_comp) {
        body += "    Word cached_fast_end = 0ULL;\n";
        if (can_const_tile) body += "    bool cached_all_const = false;\n";
    }
    string hoist_code, loop_body;
    loop_body += "    uint32_t tile_iter = 0u;\n"
                 "    for (Word block_row = row_begin; block_row < row_end; block_row += " + tile_rows + ", ++tile_iter) {\n"
                 "        if ((tile_iter & " + abort_mask + ") == 0u) {\n"
                 "            __syncthreads();\n"
                 "            if (tid == 0u) { uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
                 "                if (ab | *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1])) s_stop = 1u; }\n"
                 "            __syncthreads(); if (s_stop != 0u) { local_aborted = true; break; }\n"
                 "        }\n"
                 "        const Word block_end = (block_row + " + tile_rows + " < row_end) ? (block_row + " + tile_rows + ") : row_end;\n"
                 "        const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u;\n";

    if (ir.has_global_filter_bits != 0u) {
        loop_body += "        {\n"
                     "            Word any_b = 0ULL;\n#pragma unroll 1\n            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w];\n"
                     "            if (any_b == 0ULL) { if (tid < uint32_t(we - w0)) d_dst_bits[w0 + tid] = 0ULL; continue; }\n"
                     "        }\n";
    }
    if (has_comp) {
        if (can_const_tile) {
            loop_body += "        if (block_end > cached_fast_end) { const Word rv = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp); cached_all_const = ((rv >> 63u) != 0ULL); cached_fast_end = rv & 0x7FFFFFFFFFFFFFFFULL; }\n";
        } else {
            loop_body += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
        }
    }

    if (can_const_tile) {
        loop_body += has_comp ? "        if (cached_all_const) {\n" : "        {\n";
        loop_body += "            if (!local_aborted) {\n"
                     "                const Word r = block_row; (void)r;\n";
        for (uint32_t c = 0u; c < ir.num_cols; ++c) {
            if (ir.cols[c].is_filter_col == 0u) continue;
            EmitColumnLoad(ir.cols[c], c, "                ", loop_body, /*force_const_tile=*/true);
        }
        string cfres;
        if (!EmitExprCodeImpl(ir.filter_expr, "fc", "                ", flags, &hoist_code,
                              loop_body, cfres)) {
            return false;
        }
        loop_body += "                if (" + cfres + ".failed) { local_ovf = true; local_aborted = true; }\n"
                     "                else {\n"
                     "                    const bool pass = (" + cfres + ".valid && " + cfres + ".value != 0u);\n"
                     "                    if (tid < uint32_t(we - w0)) {\n"
                     "                        const Word wi = w0 + tid, rem = num_rows - (wi << 6u);\n"
                     "                        const Word tmask = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);\n"
                     "                        const Word out_w = pass ? " +
                     string(ir.has_global_filter_bits != 0u ? "(d_in_filter[wi] & tmask)" : "tmask") +
                     " : 0ULL;\n"
                     "                        d_dst_bits[wi] = out_w;\n"
                     "                        if (out_w != 0ULL) local_pop += Word(__popcll(out_w));\n"
                     "                    }\n"
                     "                }\n"
                     "            }\n"
                     "            continue;\n"
                     "        }\n";
    }

    if (ir.num_cols > 0u) {
        if (sub_tiles > 1u) {
            loop_body += "        #pragma unroll 1\n"
                         "        for (uint32_t u = 0u; u < " + to_string(sub_tiles) + "u; ++u) {\n"
                         "            const Word sub_row = block_row + Word(u) * 256ULL;\n"
                         "            if (sub_row >= row_end) break;\n";
        } else {
            loop_body += "        {\n            constexpr uint32_t u = 0u; const Word sub_row = block_row;\n";
        }
        if (ir.has_global_filter_bits != 0u && sub_tiles > 1u) {
            loop_body += "            const Word sub_end = (sub_row + 256ULL < row_end) ? (sub_row + 256ULL) : row_end;\n"
                         "            const Word sw0 = sub_row >> 6u, swe = (sub_end + 63ULL) >> 6u;\n"
                         "            Word s_any = 0ULL; for (Word w = sw0; w < swe; ++w) s_any |= d_in_filter[w];\n"
                         "            if (s_any == 0ULL) {\n"
                         "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n"
                         "                if (warpSize == 64) { if (tid < uint32_t(swe - sw0)) d_dst_bits[sw0 + tid] = 0ULL; }\n"
                         "                else { if ((tid & 31u) == 0u) s_wmask[u][tid >> 5u] = 0u; }\n"
                         "#else\n"
                         "                if ((tid & 31u) == 0u) s_wmask[u][tid >> 5u] = 0u;\n"
                         "#endif\n"
                         "                continue;\n"
                         "            }\n";
        }
        loop_body += "            const Word r = sub_row + tid; int pred = 0;\n"
                     "            do {\n"
                     "                if (r >= row_end || local_aborted) break;\n";
        if (ir.has_global_filter_bits != 0u) {
            loop_body += "                if (!bitValid(d_in_filter, r)) break;\n";
        }
        std::vector<bool> col_loaded(ir.num_cols, false);
        const uint32_t sip_c =
            (ir.has_sip_bloom != 0u && ir.sip_unified_col_idx < ir.num_cols &&
             IsSipBloomColEligible(ir.cols[ir.sip_unified_col_idx]))
                ? uint32_t(ir.sip_unified_col_idx)
                : uint32_t(kFusedInvalidColIdx);
        if (sip_c < ir.num_cols) {
            EmitColumnLoad(ir.cols[sip_c], sip_c, "                ", loop_body, /*force_const_tile=*/false);
            if (ir.cols[sip_c].storage_kind == FusedColStorageKind::CompressedFixed) {
                loop_body += "                if (local_aborted) break;\n";
            }
            col_loaded[sip_c] = true;
            EmitSipBloomCheck(ir, "                ", "break;", loop_body);
        }
        if (!EmitLazyAndFilterImpl(ir, "f", "                ", flags, col_loaded, &hoist_code,
                                   loop_body, /*set_pred_on_pass=*/true)) {
            return false;
        }
        loop_body += "            } while (false);\n"
                     "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n"
                     "            if (warpSize == 64) {\n"
                     "                const Word w64 = Word(__ballot(pred));\n"
                     "                if ((tid & 63u) == 0u) {\n"
                     "                    const Word wi = (sub_row >> 6u) + Word(tid >> 6u);\n"
                     "                    if ((wi << 6u) < num_rows) { d_dst_bits[wi] = w64; if (w64 != 0ULL) local_pop += Word(__popcll(w64)); }\n"
                     "                }\n"
                     "            } else {\n"
                     "                const uint32_t m = uint32_t(__ballot(pred));\n"
                     "                if ((tid & 31u) == 0u) s_wmask[u][tid >> 5u] = m;\n"
                     "            }\n"
                     "#else\n"
                     "            const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);\n"
                     "            if ((tid & 31u) == 0u) s_wmask[u][tid >> 5u] = m;\n"
                     "#endif\n"
                     "        }\n"
                     "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n"
                     "        if (warpSize != 64) {\n"
                     "            __syncthreads();\n"
                     "            if (tid < uint32_t(we - w0)) {\n"
                     "                const uint32_t su = tid >> 2u, sw = (tid & 3u) * 2u;\n"
                     "                const Word w64 = Word(s_wmask[su][sw]) | (Word(s_wmask[su][sw + 1u]) << 32u);\n"
                     "                d_dst_bits[w0 + tid] = w64; if (w64 != 0ULL) local_pop += Word(__popcll(w64));\n"
                     "            }\n"
                     "            __syncthreads();\n"
                     "        }\n"
                     "#else\n"
                     "        __syncthreads();\n"
                     "        if (tid < uint32_t(we - w0)) {\n"
                     "            const uint32_t su = tid >> 2u, sw = (tid & 3u) * 2u;\n"
                     "            const Word w64 = Word(s_wmask[su][sw]) | (Word(s_wmask[su][sw + 1u]) << 32u);\n"
                     "            d_dst_bits[w0 + tid] = w64; if (w64 != 0ULL) local_pop += Word(__popcll(w64));\n"
                     "        }\n"
                     "        __syncthreads();\n"
                     "#endif\n";
    }
    body += hoist_code;
    body += loop_body;

    body += "    }\n"
            "    if (local_ovf) atomicOr(&d_flags[0], 1u);\n"
            "    if (local_fb) atomicOr(&d_flags[1], 1u);\n"
            "    __syncthreads();\n"
            "    s_pop[tid] = local_pop; __syncthreads();\n"
            "    #pragma unroll 1\n"
            "    for (uint32_t s = 128u; s > 0u; s >>= 1u) { if (tid < s) s_pop[tid] += s_pop[tid + s]; __syncthreads(); }\n"
            "    if (tid == 0u && s_pop[0] != 0ULL) atomicAddU64(d_popcount, s_pop[0]);\n"
            "}\n";
    ksrc = std::move(body);
    return true;
}

} // namespace tenzza::jit::detail
