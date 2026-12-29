// SPDX-License-Identifier: Apache-2.0
// Composable SourceBrick, FilterBrick, and ComputeBrick emitters over DialectOps.
// Pure host C++20/C++23: zero CUDA/HIP/Metal runtime headers.

#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/expr_cast_spec.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr bool IsSignedIntDType(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64;
}

constexpr bool IsUnsignedIntDType(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64;
}

constexpr bool IsFloatDType(int32_t dt) noexcept {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

constexpr bool IsNumeric64DType(int32_t dt) noexcept {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt) || IsFloatDType(dt);
}

constexpr bool IsScalarEmitDType(int32_t dt) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL) || dt == TENZZA_DTYPE_I128;
}

uint32_t ResolveDecimalWidthLocal(uint8_t aux_u8, int64_t imm_i64, uint32_t default_w) noexcept {
    if (aux_u8 != 0u) return static_cast<uint32_t>(aux_u8);
    const uint32_t hi = static_cast<uint32_t>(static_cast<uint64_t>(imm_i64) >> 32u);
    return (hi > 0u && hi <= default_w) ? hi : default_w;
}

string NarrowCastFromU64Expr(int32_t dtype, const string &word_expr) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:   return "Int(int8_t(" + word_expr + " & 0xFFULL))";
    case TENZZA_DTYPE_I16:  return "Int(int16_t(" + word_expr + " & 0xFFFFULL))";
    case TENZZA_DTYPE_I32:  return "Int(int32_t(" + word_expr + " & 0xFFFFFFFFULL))";
    case TENZZA_DTYPE_I64:  return "Int(" + word_expr + ")";
    case TENZZA_DTYPE_U8:   return "(" + word_expr + " & 0xFFULL)";
    case TENZZA_DTYPE_U16:  return "(" + word_expr + " & 0xFFFFULL)";
    case TENZZA_DTYPE_U32:  return "(" + word_expr + " & 0xFFFFFFFFULL)";
    case TENZZA_DTYPE_U64:  return "Word(" + word_expr + ")";
    default:                return word_expr;
    }
}

string RejectAction(const string &active_var) {
    return "{ " + active_var + " = false; break; }";
}

bool FailCtx(BrickEmitContext &ctx, const string &msg) {
    ctx.error = msg;
    return false;
}

void EmitInlineInListBitsetBuild(const StageInListSpec &il,
                                 std::size_t idx,
                                 const string &indent,
                                 string &out) {
    const string k = to_string(idx);
    const string bslot = to_string(il.const_base_slot);
    const string nval = to_string(il.num_values);
    const bool is_signed = IsSignedIntDType(il.dtype);
    const string btype = is_signed ? "Int" : "Word";
    const string v0 = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u]");
    const string vj = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u + _ilj]");

    out += indent + btype + " in" + k + "_base = " + v0 + ";\n";
    out += indent + "for (uint32_t _ilj = 1u; _ilj < " + nval + "u; ++_ilj) {\n";
    out += indent + "    const " + btype + " _ilv = " + vj + ";\n";
    out += indent + "    if (_ilv < in" + k + "_base) in" + k + "_base = _ilv;\n";
    out += indent + "}\n";
    out += indent + "Word in" + k + "_mask = 0ULL;\n";
    out += indent + "for (uint32_t _ilj = 0u; _ilj < " + nval + "u; ++_ilj) {\n";
    out += indent + "    const " + btype + " _ilv = " + vj + ";\n";
    out += indent + "    const Word _ilo = Word(_ilv) - Word(in" + k + "_base);\n";
    out += indent + "    if (_ilo < 64ULL) in" + k + "_mask |= (1ULL << _ilo);\n";
    out += indent + "}\n";
}

} // namespace

BrickEmitContext::BrickEmitContext(const StageIR &stage_ir, const DialectOps &dialect_ops)
    : ir(stage_ir),
      dialect(dialect_ops),
      col_loaded(stage_ir.col_loads.Size(), false),
      reg_emitted(kStageMaxRegs, false),
      reg_dtype(kStageMaxRegs, -1),
      reg_def_pc(kStageMaxRegs, -1),
      comp_slots(stage_ir.col_loads.Size(), kStageInvalidLoadId),
      in_list_bitset_ready(stage_ir.in_lists.size(), false),
      num_comp_cols(0u),
      smem_comp_cols(0u),
      use_comp_cache(false),
      in_row_do_loop(false),
      sections(),
      flags(sections.prelude_flags),
      row_var("r") {
    for (std::size_t i = 0u; i < ir.col_loads.Size(); ++i) {
        if (ir.col_loads.entries[i].source_kind == StageSourceKind::FIXED_COMP_REF) {
            comp_slots[i] = static_cast<uint16_t>(num_comp_cols++);
        }
    }
    smem_comp_cols = (num_comp_cols < kStageSmemCompCap) ? num_comp_cols : kStageSmemCompCap;
    use_comp_cache = (smem_comp_cols > 0u);
    if (num_comp_cols > 0u) {
        flags.comp_cache = true;
        flags.comp_cfg.num_comp = num_comp_cols;
        flags.comp_cfg.smem_comp = smem_comp_cols;
        flags.comp_cfg.need_const = true;
        flags.comp_cfg.need_rle = true;
        flags.comp_cfg.need_bp = true;
        flags.comp_cfg.need_dfor_slow = true;
        flags.comp_cfg.need_byte_split = true;
        flags.comp_cfg.need_uncomp = true;
        flags.comp_cfg.need_null = false;
        for (const auto &e : ir.col_loads.entries) {
            if (e.source_kind == StageSourceKind::FIXED_COMP_REF && e.has_nulls != 0u) {
                flags.comp_cfg.need_null = true;
                break;
            }
        }
    }

    for (std::size_t pc = 0u; pc < ir.instrs.size(); ++pc) {
        const auto &ins = ir.instrs[pc];
        if (ins.dst_reg < kStageMaxRegs) {
            reg_dtype[ins.dst_reg] = static_cast<int32_t>(ins.result_dtype);
            reg_def_pc[ins.dst_reg] = static_cast<int32_t>(pc);
        }
    }
    for (const auto &p : ir.probes) {
        if (p.out_build_rid_reg < kStageMaxRegs) {
            reg_dtype[p.out_build_rid_reg] = TENZZA_DTYPE_I32;
        }
    }
}

bool SourceBrick::EmitColumnLoadIfNeeded(BrickEmitContext &ctx,
                                         uint16_t load_id,
                                         const std::string &indent,
                                         std::string &out) {
    if (load_id >= ctx.ir.col_loads.Size()) {
        return FailCtx(ctx, "SourceBrick: load_id out of range");
    }
    if (ctx.col_loaded[load_id]) {
        return true;
    }

    const auto &col = ctx.ir.col_loads.entries[load_id];
    const string id = to_string(load_id);
    const string &row = ctx.row_var;

    switch (col.source_kind) {
    case StageSourceKind::FLAT: {
        const string type = ctx.dialect.ScalarTypeName(col.dtype);
        if (type.empty()) {
            return FailCtx(ctx, "SourceBrick: unsupported FLAT dtype");
        }
        if (col.has_nulls != 0u) {
            ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id +
                   "_ok = bitValid(static_cast<const Word*>(d_cols->d_flat[" + id + "u].valid), " +
                   row + "); (void)c" + id + "_ok;\n";
        } else {
            out += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
        }
        if (col.dtype == TENZZA_DTYPE_I128) {
            ctx.flags.wide = true;
            out += indent + "const Wide c" + id + "_v = " +
                   (col.has_nulls != 0u
                        ? ("c" + id + "_ok ? loadWideRaw(d_cols->d_flat[" + id + "u].data, " + row +
                           ") : Wide(0)")
                        : ("loadWideRaw(d_cols->d_flat[" + id + "u].data, " + row + ")")) +
                   ";\n";
        } else if (col.dtype == TENZZA_DTYPE_BOOL) {
            const string lexpr = "static_cast<Byte>(static_cast<const Byte*>(d_cols->d_flat[" +
                                 id + "u].data)[" + row + "] != 0u)";
            out += indent + "const Byte c" + id + "_v = " +
                   (col.has_nulls != 0u ? ("c" + id + "_ok ? " + lexpr + " : Byte(0)") : lexpr) +
                   ";\n";
        } else {
            const string lexpr = "static_cast<const " + type + "*>(d_cols->d_flat[" + id +
                                 "u].data)[" + row + "]";
            out += indent + "const " + type + " c" + id + "_v = " +
                   (col.has_nulls != 0u
                        ? ("c" + id + "_ok ? " + lexpr + " : static_cast<" + type + ">(0)")
                        : lexpr) +
                   ";\n";
        }
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::FIXED_COMP_REF: {
        const string type = ctx.dialect.ScalarTypeName(col.dtype);
        if (type.empty() || col.dtype == TENZZA_DTYPE_I128) {
            return FailCtx(ctx, "SourceBrick: unsupported FIXED_COMP_REF dtype");
        }
        const uint16_t cs = ctx.comp_slots[load_id];
        if (cs == kStageInvalidLoadId) {
            return FailCtx(ctx, "SourceBrick: missing comp_slot for FIXED_COMP_REF");
        }
        ctx.flags.comp_cache = true;
        if (col.has_nulls != 0u) ctx.flags.comp_cfg.need_null = true;

        const string cs_s = to_string(cs);
        if (ctx.use_comp_cache && cs < ctx.smem_comp_cols) {
            out += indent + "const CompLoadRes c" + id + "_lr = loadCompScalar(d_cols->d_comp[" +
                   cs_s + "u], " + cs_s + "u, " + row + ", s_comp);\n";
        } else {
            out += indent + "const CompLoadRes c" + id + "_lr = loadCompScalarSlow(&d_cols->d_comp[" +
                   cs_s + "u], " + cs_s + "u, " + row + ", nullptr);\n";
        }
        if (ctx.in_row_do_loop) {
            out += indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true; active = false; break; }\n";
        } else {
            out += indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true; }\n";
        }
        out += indent + "const bool c" + id + "_ok = (c" + id + "_lr.ok != 0u) && !local_aborted; (void)c" +
               id + "_ok;\n";
        out += indent + "const Word c" + id + "_raw = c" + id + "_lr.val;\n";

        if (col.dtype == TENZZA_DTYPE_BOOL) {
            out += indent + "const Byte c" + id + "_v = (c" + id + "_raw != 0ULL) ? Byte(1) : Byte(0);\n";
        } else if (col.dtype == TENZZA_DTYPE_F32) {
            ctx.flags.float_bits = true;
            out += indent + "const float c" + id + "_v = " +
                   ctx.dialect.BitsToFloatExpr("c" + id + "_raw") + ";\n";
        } else if (col.dtype == TENZZA_DTYPE_F64) {
            ctx.flags.float_bits = true;
            out += indent + "const double c" + id + "_v = " +
                   ctx.dialect.BitsToDoubleExpr("c" + id + "_raw") + ";\n";
        } else {
            out += indent + "const " + type + " c" + id + "_v = static_cast<" + type + ">(c" + id +
                   "_raw);\n";
        }
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::VARCHAR_DICT_REF:
    case StageSourceKind::VARCHAR_DICT_TRANSIENT: {
        out += indent + "const uint32_t c" + id + "_raw = static_cast<const uint32_t*>(d_cols->d_flat[" +
               id + "u].data)[" + row + "];\n";
        if (col.has_nulls != 0u) {
            ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id + "_ok = (c" + id +
                   "_raw != 0xFFFFFFFFu) && bitValid(static_cast<const Word*>(d_cols->d_flat[" +
                   id + "u].valid), " + row + "); (void)c" + id + "_ok;\n";
        } else {
            out += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
        }
        out += indent + "const uint32_t c" + id + "_v = c" + id + "_ok ? c" + id + "_raw : 0u;\n";
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::ROW_ID_ARANGE: {
        const string type = ctx.dialect.ScalarTypeName(col.dtype);
        if (type.empty()) {
            return FailCtx(ctx, "SourceBrick: unsupported ROW_ID_ARANGE dtype");
        }
        out += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
        out += indent + "const " + type + " c" + id + "_v = static_cast<" + type + ">(" + row + ");\n";
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::INDEXED_GATHER: {
        if (col.index_reg >= kStageMaxRegs) {
            return FailCtx(ctx, "SourceBrick: INDEXED_GATHER invalid index_reg");
        }
        if (!ctx.reg_emitted[col.index_reg]) {
            if (ctx.reg_def_pc[col.index_reg] >= 0) {
                if (!ComputeBrick::EmitExprCone(ctx, col.index_reg, indent, out)) {
                    return false;
                }
            } else {
                return FailCtx(ctx, "SourceBrick: INDEXED_GATHER index_reg not emitted");
            }
        }
        const string type = ctx.dialect.ScalarTypeName(col.dtype);
        if (type.empty()) {
            return FailCtx(ctx, "SourceBrick: unsupported INDEXED_GATHER dtype");
        }
        const string ir_name = "r" + to_string(col.index_reg);
        out += indent + "/* INDEXED_GATHER table=" + to_string(col.source_table_id) +
               " col=" + to_string(col.orig_col_idx) + " via " + ir_name + " */\n";
        out += indent + "const bool c" + id + "_idx_ok = " + ir_name + ".valid && !" + ir_name +
               ".failed && (Int(" + ir_name + ".value) >= 0LL);\n";
        out += indent + "const Word c" + id + "_grow = c" + id + "_idx_ok ? Word(Int(" + ir_name +
               ".value)) : 0ULL;\n";
        if (col.has_nulls != 0u) {
            ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id + "_ok = c" + id +
                   "_idx_ok && bitValid(static_cast<const Word*>(d_cols->d_flat[" + id +
                   "u].valid), c" + id + "_grow); (void)c" + id + "_ok;\n";
        } else {
            out += indent + "const bool c" + id + "_ok = c" + id + "_idx_ok; (void)c" + id + "_ok;\n";
        }
        if (col.dtype == TENZZA_DTYPE_I128) {
            ctx.flags.wide = true;
            out += indent + "const Wide c" + id + "_v = c" + id +
                   "_ok ? loadWideRaw(d_cols->d_flat[" + id + "u].data, c" + id + "_grow) : Wide(0);\n";
        } else if (col.dtype == TENZZA_DTYPE_BOOL) {
            out += indent + "const Byte c" + id + "_v = c" + id +
                   "_ok ? static_cast<Byte>(static_cast<const Byte*>(d_cols->d_flat[" + id +
                   "u].data)[c" + id + "_grow] != 0u) : Byte(0);\n";
        } else {
            out += indent + "const " + type + " c" + id + "_v = c" + id +
                   "_ok ? static_cast<const " + type + "*>(d_cols->d_flat[" + id + "u].data)[c" +
                   id + "_grow] : static_cast<" + type + ">(0);\n";
        }
        ctx.col_loaded[load_id] = true;
        return true;
    }
    }
    return FailCtx(ctx, "SourceBrick: unknown StageSourceKind");
}

bool FilterBrick::EmitBlockSetup(BrickEmitContext &ctx,
                                 std::string &decls_out,
                                 std::string &setup_out,
                                 std::string &reg_load_out,
                                 uint32_t *smem_bytes_out) {
    uint32_t smem_bytes = 0u;
    bool has_any_bitset = false;
    for (std::size_t i = 0u; i < ctx.ir.in_lists.size(); ++i) {
        const auto &il = ctx.ir.in_lists[i];
        if (il.use_bitset == 0u || (il.negated != 0u && il.has_null_entry != 0u)) {
            continue;
        }
        if (il.const_base_slot == kStageNoSlot || il.num_values == 0u ||
            il.num_values > kStageMaxInListValues) {
            return FailCtx(ctx, "FilterBrick: invalid IN_LIST bitset literal binding");
        }
        if (!IsSignedIntDType(il.dtype) && !IsUnsignedIntDType(il.dtype)) {
            return FailCtx(ctx, "FilterBrick: IN_LIST bitset requires integer dtype");
        }
        const string k = to_string(i);
        const bool is_signed = IsSignedIntDType(il.dtype);
        const string btype = is_signed ? "Int" : "Word";

        decls_out += "    " + ctx.dialect.SharedDecl(btype, "s_in" + k + "_base") + "\n";
        decls_out += "    " + ctx.dialect.SharedDecl("Word", "s_in" + k + "_mask") + "\n";
        smem_bytes += 16u;

        if (!has_any_bitset) {
            setup_out += "    if (tid == 0u) {\n";
            has_any_bitset = true;
        }
        const string bslot = to_string(il.const_base_slot);
        const string nval = to_string(il.num_values);
        const string v0 = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u]");
        const string vj = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u + _j]");
        setup_out += "        {\n";
        setup_out += "            " + btype + " _lo = " + v0 + ";\n";
        setup_out += "            for (uint32_t _j = 1u; _j < " + nval + "u; ++_j) {\n";
        setup_out += "                const " + btype + " _v = " + vj + ";\n";
        setup_out += "                if (_v < _lo) _lo = _v;\n";
        setup_out += "            }\n";
        setup_out += "            Word _mk = 0ULL;\n";
        setup_out += "            for (uint32_t _j = 0u; _j < " + nval + "u; ++_j) {\n";
        setup_out += "                const " + btype + " _v = " + vj + ";\n";
        setup_out += "                const Word _off = Word(_v) - Word(_lo);\n";
        setup_out += "                if (_off < 64ULL) _mk |= (1ULL << _off);\n";
        setup_out += "            }\n";
        setup_out += "            s_in" + k + "_base = _lo;\n";
        setup_out += "            s_in" + k + "_mask = _mk;\n";
        setup_out += "        }\n";

        reg_load_out += "    const " + btype + " in" + k + "_base = s_in" + k + "_base;\n";
        reg_load_out += "    const Word in" + k + "_mask = s_in" + k + "_mask;\n";
        ctx.in_list_bitset_ready[i] = true;
    }
    if (has_any_bitset) {
        setup_out += "    }\n";
    }
    if (smem_bytes_out != nullptr) *smem_bytes_out += smem_bytes;
    return true;
}

bool FilterBrick::EmitSipBloom(BrickEmitContext &ctx,
                               const std::string &active_var,
                               const std::string &indent,
                               std::string &out) {
    if (!ctx.in_row_do_loop) {
        return FailCtx(ctx, "FilterBrick::EmitSipBloom requires ctx.in_row_do_loop == true");
    }
    if (ctx.ir.sip_bloom.enabled == 0u) {
        return FailCtx(ctx, "FilterBrick: SIP_BLOOM clause emitted with sip_bloom disabled");
    }
    const uint16_t lid = ctx.ir.sip_bloom.key_load_id;
    if (lid >= ctx.ir.col_loads.Size()) {
        return FailCtx(ctx, "FilterBrick: sip_bloom.key_load_id out of range");
    }
    const auto &col = ctx.ir.col_loads.entries[lid];
    if (col.source_kind == StageSourceKind::VARCHAR_DICT_REF ||
        col.source_kind == StageSourceKind::VARCHAR_DICT_TRANSIENT ||
        !IsScalarEmitDType(col.dtype)) {
        return FailCtx(ctx, "FilterBrick: unsupported column kind/dtype for SIP_BLOOM");
    }
    if (!SourceBrick::EmitColumnLoadIfNeeded(ctx, lid, indent, out)) {
        return false;
    }

    ctx.flags.sip_bloom = true;
    ctx.flags.hash64 = true;

    const string id = to_string(lid);
    const string rej = RejectAction(active_var);
    string kh;
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        kh = "splitMix64(Word(Int(c" + id + "_v)))";
        break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
        kh = "splitMix64(Word(c" + id + "_v))";
        break;
    case TENZZA_DTYPE_BOOL:
        kh = "splitMix64((c" + id + "_v != 0u) ? 1ULL : 0ULL)";
        break;
    case TENZZA_DTYPE_F32:
        ctx.flags.order_key_f32 = true;
        kh = "splitMix64(Word(floatOrderKey(c" + id + "_v)))";
        break;
    case TENZZA_DTYPE_F64:
        ctx.flags.order_key_f64 = true;
        kh = "splitMix64(doubleOrderKey(c" + id + "_v))";
        break;
    case TENZZA_DTYPE_I128:
        ctx.flags.wide = true;
        kh = "combineHash64(splitMix64(Word(Bits(c" + id + "_v))), splitMix64(Word(Bits(c" + id + "_v) >> 64u)))";
        break;
    default:
        return FailCtx(ctx, "FilterBrick: unsupported SIP_BLOOM scalar dtype");
    }

    out += indent + "if (!c" + id + "_ok) " + rej + "\n";
    if (ctx.ir.sip_bloom.has_zonemap != 0u && IsSignedIntDType(col.dtype)) {
        out += indent + "if (d_cols->sip_has_zonemap != 0u && (Int(c" + id +
               "_v) < d_cols->sip_min_i64 || Int(c" + id + "_v) > d_cols->sip_max_i64)) " +
               rej + "\n";
    }
    out += indent + "if (!sipBloomTest(d_cols->d_sip_bloom_words, d_cols->sip_bloom_num_blocks, " +
           kh + ")) " + rej + "\n";
    return true;
}

bool FilterBrick::EmitFilterClause(BrickEmitContext &ctx,
                                   std::size_t clause_idx,
                                   const std::string &active_var,
                                   const std::string &indent,
                                   std::string &out) {
    if (!ctx.in_row_do_loop) {
        return FailCtx(ctx, "FilterBrick::EmitFilterClause requires ctx.in_row_do_loop == true");
    }
    if (clause_idx >= ctx.ir.filters.size()) {
        return FailCtx(ctx, "FilterBrick: clause_idx out of range");
    }
    const auto &clause = ctx.ir.filters[clause_idx];
    const string rej = RejectAction(active_var);

    switch (static_cast<StageFilterKind>(clause.kind)) {
    case StageFilterKind::SIP_BLOOM:
        return EmitSipBloom(ctx, active_var, indent, out);

    case StageFilterKind::IN_LIST: {
        if (clause.in_list_idx >= ctx.ir.in_lists.size()) {
            return FailCtx(ctx, "FilterBrick: IN_LIST index out of range");
        }
        const auto &il = ctx.ir.in_lists[clause.in_list_idx];
        if (il.const_base_slot == kStageNoSlot || il.num_values == 0u ||
            il.num_values > kStageMaxInListValues) {
            return FailCtx(ctx, "FilterBrick: IN_LIST requires canonical literal bindings (1..64)");
        }
        if (il.dtype == TENZZA_DTYPE_I128 || !IsScalarEmitDType(il.dtype)) {
            return FailCtx(ctx, "FilterBrick: unsupported IN_LIST dtype");
        }
        // SQL 3-valued logic: WHERE x NOT IN (..., NULL) is ALWAYS FALSE or NULL -> always rejects!
        if (il.negated != 0u && il.has_null_entry != 0u) {
            out += indent + "/* IN_LIST #" + to_string(clause.in_list_idx) +
                   ": NOT IN with NULL entry always yields FALSE/NULL in WHERE */\n";
            out += indent + active_var + " = false; break;\n";
            return true;
        }
        if (!SourceBrick::EmitColumnLoadIfNeeded(ctx, il.load_id, indent, out)) {
            return false;
        }
        const string lid = to_string(il.load_id);
        const string ik = to_string(clause.in_list_idx);
        const string ck = "f" + to_string(clause_idx);
        out += indent + "if (!c" + lid + "_ok) " + rej + "\n";

        if (il.use_bitset != 0u) {
            if (!IsSignedIntDType(il.dtype) && !IsUnsignedIntDType(il.dtype)) {
                return FailCtx(ctx, "FilterBrick: IN_LIST bitset requires integer dtype");
            }
            if (!ctx.in_list_bitset_ready[clause.in_list_idx]) {
                EmitInlineInListBitsetBuild(il, clause.in_list_idx, indent, out);
                ctx.in_list_bitset_ready[clause.in_list_idx] = true;
            }
            if (IsSignedIntDType(il.dtype)) {
                out += indent + "const Int " + ck + "_val = Int(c" + lid + "_v);\n";
                out += indent + "const Word " + ck + "_off = Word(" + ck + "_val) - Word(in" + ik + "_base);\n";
                out += indent + "const bool " + ck + "_hit = (" + ck + "_val >= in" + ik +
                       "_base) && (" + ck + "_off < 64ULL) && (((in" + ik + "_mask >> " + ck +
                       "_off) & 1ULL) != 0ULL);\n";
            } else {
                out += indent + "const Word " + ck + "_val = Word(c" + lid + "_v);\n";
                out += indent + "const Word " + ck + "_off = " + ck + "_val - in" + ik + "_base;\n";
                out += indent + "const bool " + ck + "_hit = (" + ck + "_val >= in" + ik +
                       "_base) && (" + ck + "_off < 64ULL) && (((in" + ik + "_mask >> " + ck +
                       "_off) & 1ULL) != 0ULL);\n";
            }
        } else {
            const string bslot = to_string(il.const_base_slot);
            const string nval = to_string(il.num_values);
            const string type = ctx.dialect.ScalarTypeName(il.dtype);
            out += indent + "bool " + ck + "_hit = false;\n";
            if (il.num_values <= 8u) {
                out += indent + "#pragma unroll\n";
            }
            out += indent + "for (uint32_t _ij = 0u; _ij < " + nval + "u; ++_ij) {\n";
            if (il.dtype == TENZZA_DTYPE_F32) {
                ctx.flags.float_bits = true;
                ctx.flags.compare = true;
                out += indent + "    if (compare(c" + lid + "_v, " +
                       ctx.dialect.BitsToFloatExpr("d_consts[" + bslot + "u + _ij]") +
                       ") == 0) { " + ck + "_hit = true; break; }\n";
            } else if (il.dtype == TENZZA_DTYPE_F64) {
                ctx.flags.float_bits = true;
                ctx.flags.compare = true;
                out += indent + "    if (compare(c" + lid + "_v, " +
                       ctx.dialect.BitsToDoubleExpr("d_consts[" + bslot + "u + _ij]") +
                       ") == 0) { " + ck + "_hit = true; break; }\n";
            } else if (il.dtype == TENZZA_DTYPE_BOOL) {
                out += indent + "    if (c" + lid + "_v == static_cast<Byte>(d_consts[" + bslot +
                       "u + _ij] != 0ULL)) { " + ck + "_hit = true; break; }\n";
            } else {
                out += indent + "    if (c" + lid + "_v == static_cast<" + type + ">(d_consts[" +
                       bslot + "u + _ij])) { " + ck + "_hit = true; break; }\n";
            }
            out += indent + "}\n";
        }
        if (il.negated == 0u) {
            out += indent + "if (!" + ck + "_hit) " + rej + "\n";
        } else {
            out += indent + "if (" + ck + "_hit) " + rej + "\n";
        }
        return true;
    }

    case StageFilterKind::EXPR_PRED: {
        if (clause.pred_reg >= kStageMaxRegs) {
            return FailCtx(ctx, "FilterBrick: EXPR_PRED pred_reg out of range");
        }
        if (!ComputeBrick::EmitExprCone(ctx, static_cast<uint8_t>(clause.pred_reg), indent, out)) {
            return false;
        }
        const string pname = "r" + to_string(clause.pred_reg);
        out += indent + "if (" + pname + ".failed) { local_ovf = true; local_aborted = true; " +
               active_var + " = false; break; }\n";
        out += indent + "if (!" + pname + ".valid || !" + pname + ".value) " + rej + "\n";
        return true;
    }
    }
    return FailCtx(ctx, "FilterBrick: unknown StageFilterKind");
}

bool ComputeBrick::EmitExprInstr(BrickEmitContext &ctx,
                                 std::size_t instr_idx,
                                 const std::string &indent,
                                 std::string &out) {
    if (instr_idx >= ctx.ir.instrs.size()) {
        return FailCtx(ctx, "ComputeBrick: instr_idx out of range");
    }
    const auto &ins = ctx.ir.instrs[instr_idx];
    if (ins.dst_reg >= kStageMaxRegs) {
        return FailCtx(ctx, "ComputeBrick: dst_reg out of range");
    }
    if (ctx.reg_emitted[ins.dst_reg]) {
        return true;
    }

    const uint8_t op = ins.opcode;
    const int32_t dt = static_cast<int32_t>(ins.result_dtype);
    const bool is_varchar_reg = (dt == TENZZA_DTYPE_VARCHAR);
    if (!IsScalarEmitDType(dt) &&
        !(is_varchar_reg && (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_REFERENCE))) {
        return FailCtx(ctx, "ComputeBrick: unsupported result_dtype");
    }

    const bool is_wide = (dt == TENZZA_DTYPE_I128);
    const bool is_flt = IsFloatDType(dt);
    if (is_wide) ctx.flags.wide = true;
    ctx.flags.cell = true;

    const string type = is_varchar_reg ? "uint32_t" : ctx.dialect.ScalarTypeName(dt);
    if (type.empty()) {
        return FailCtx(ctx, "ComputeBrick: empty ScalarTypeName");
    }

    const uint8_t use = StageInstrRegOperandMask(op, ins.src1_reg, ins.aux_u8);
    const uint8_t ops[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
    string names[3], vals[3], valid, failed;
    int32_t sdts[3] = {-1, -1, -1};
    for (unsigned p = 0u; p < 3u; ++p) {
        if ((use & (1u << p)) == 0u) continue;
        if (ops[p] >= kStageMaxRegs || !ctx.reg_emitted[ops[p]]) {
            return FailCtx(ctx, "ComputeBrick: operand register not emitted before use");
        }
        sdts[p] = ctx.reg_dtype[ops[p]];
        names[p] = "r" + to_string(ops[p]);
        vals[p] = names[p] + ".value";
        if (!valid.empty()) { valid += " && "; failed += " || "; }
        valid += names[p] + ".valid";
        failed += names[p] + ".failed";
    }

    const string &left = vals[0];
    const string &right = vals[1];
    const string &first = names[0];
    const string &second = names[1];
    const string cmp = "compare(" + left + ", " + right + ")";
    const string cslot = "d_consts[" + to_string(ins.const_slot_idx) + "u]";
    const string null_v = "missing<" + type + ">()";
    const string fail_v = "missing<" + type + ">(true)";
    const string code = to_string(op);
    auto mk_good = [&](const string &v) { return "good(static_cast<" + type + ">(" + v + "))"; };
    auto opt_arg = [&](int cap) -> string {
        if (use == 1u) return "Int(" + cslot + ")";
        if (cap > 0 && IsUnsignedIntDType(sdts[1])) {
            return "Int(" + right + " > " + to_string(cap) + "u ? " + to_string(cap) + "u : " + right + ")";
        }
        return "Int(" + right + ")";
    };

    string rhs;
    bool strict = (use != 0u);

    switch (op) {
    case TENZZA_EOP_COLUMN: {
        if (!SourceBrick::EmitColumnLoadIfNeeded(ctx, ins.load_id, indent, out)) {
            return false;
        }
        const string cid = to_string(ins.load_id);
        rhs = "Cell<" + type + ">{static_cast<" + type + ">(c" + cid + "_v), c" + cid + "_ok, false}";
        break;
    }
    case TENZZA_EOP_CONSTANT:
        if ((ins.flags & kStageInstrFlagConstNull) != 0u) {
            rhs = null_v;
        } else {
            if (ins.const_slot_idx == kStageNoSlot) {
                return FailCtx(ctx, "ComputeBrick: CONSTANT missing canonical const_slot_idx");
            }
            if (is_wide) {
                ctx.flags.wide = true;
                rhs = "good(Wide((Bits(d_consts[" + to_string(uint32_t(ins.const_slot_idx) + 1u) +
                      "u]) << 64u) | Bits(" + cslot + ")))";
            } else if (dt == TENZZA_DTYPE_F32) {
                ctx.flags.float_bits = true;
                rhs = mk_good(ctx.dialect.BitsToFloatExpr(cslot));
            } else if (dt == TENZZA_DTYPE_F64) {
                ctx.flags.float_bits = true;
                rhs = mk_good(ctx.dialect.BitsToDoubleExpr(cslot));
            } else if (dt == TENZZA_DTYPE_BOOL) {
                rhs = mk_good(cslot + " != 0ULL");
            } else {
                rhs = mk_good(cslot);
            }
        }
        break;
    case TENZZA_EOP_STRING_PRED_REF:
        rhs = "predicate(d_string_preds ? d_string_preds[" + to_string(ins.src0_reg) +
              "ULL * num_rows + " + ctx.row_var + "] : Byte(2))";
        break;
    case TENZZA_EOP_REFERENCE:
        rhs = first;
        break;
    case TENZZA_EOP_CASE_WHEN:
        if (sdts[0] != TENZZA_DTYPE_BOOL || sdts[1] != dt || sdts[2] != dt) {
            return FailCtx(ctx, "ComputeBrick: CASE_WHEN requires BOOL condition and matching branch dtypes");
        }
        strict = false;
        failed = first + ".failed";
        rhs = "(" + first + ".valid && " + left + ") ? " + second + " : " + names[2];
        break;
    case TENZZA_EOP_COALESCE:
        if (sdts[0] != dt || sdts[1] != dt) {
            return FailCtx(ctx, "ComputeBrick: COALESCE operand dtype mismatch");
        }
        strict = false;
        failed = first + ".failed";
        rhs = first + ".valid ? " + first + " : " + second;
        break;
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR: {
        if (dt != TENZZA_DTYPE_BOOL || sdts[0] != TENZZA_DTYPE_BOOL || sdts[1] != TENZZA_DTYPE_BOOL) {
            return FailCtx(ctx, "ComputeBrick: AND/OR requires BOOL operands and BOOL result");
        }
        strict = false;
        const bool is_or = (op == TENZZA_EOP_OR);
        const string t = is_or ? "" : "!";
        rhs = "((" + first + ".valid && " + t + left + ") || (" + second + ".valid && " + t +
              right + ")) ? " + mk_good(is_or ? "1" : "0") + " : ((" + valid + ") ? " +
              mk_good(is_or ? "0" : "1") + " : " + null_v + ")";
        break;
    }
    case TENZZA_EOP_NOT:
        if (dt != TENZZA_DTYPE_BOOL || sdts[0] != TENZZA_DTYPE_BOOL) {
            return FailCtx(ctx, "ComputeBrick: NOT requires BOOL operand and BOOL result");
        }
        rhs = mk_good("!" + left);
        break;
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
        if (dt != TENZZA_DTYPE_BOOL) {
            return FailCtx(ctx, "ComputeBrick: IS_NULL/IS_NOT_NULL requires BOOL result");
        }
        strict = false;
        rhs = mk_good(string(op == TENZZA_EOP_IS_NULL ? "!" : "") + first + ".valid");
        break;
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
        if (dt != TENZZA_DTYPE_BOOL || sdts[0] != TENZZA_DTYPE_BOOL) {
            return FailCtx(ctx, "ComputeBrick: IS_TRUE/IS_FALSE requires BOOL operand and BOOL result");
        }
        strict = false;
        rhs = mk_good(string(op >= TENZZA_EOP_IS_NOT_TRUE ? "!(" : "(") + first + ".valid && " +
                      (op == TENZZA_EOP_IS_FALSE || op == TENZZA_EOP_IS_NOT_FALSE ? "!" : "") +
                      left + ")");
        break;
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        if (dt != TENZZA_DTYPE_BOOL || sdts[0] != sdts[1]) {
            return FailCtx(ctx, "ComputeBrick: IS_[NOT_]DISTINCT_FROM requires matching operands and BOOL result");
        }
        strict = false;
        ctx.flags.compare = true;
        rhs = mk_good(string(op == TENZZA_EOP_IS_DISTINCT_FROM ? "!(" : "(") + first +
                      ".valid == " + second + ".valid && (!" + first + ".valid || " + cmp +
                      " == 0))");
        break;
    case TENZZA_EOP_NULLIF:
        if (sdts[0] != dt || sdts[1] != dt) {
            return FailCtx(ctx, "ComputeBrick: NULLIF operand dtype mismatch");
        }
        strict = false;
        ctx.flags.compare = true;
        rhs = "((" + valid + ") && " + cmp + " == 0) ? " + null_v + " : " + first;
        break;
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
        if (sdts[0] != dt || sdts[1] != dt) {
            return FailCtx(ctx, "ComputeBrick: GREATEST/LEAST operand dtype mismatch");
        }
        strict = false;
        ctx.flags.compare = true;
        rhs = "(!" + first + ".valid || (" + second + ".valid && " + cmp +
              (op == TENZZA_EOP_GREATEST ? " < 0" : " > 0") + ")) ? " + second + " : " + first;
        break;
    case TENZZA_EOP_EQUAL:
    case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
        if (dt != TENZZA_DTYPE_BOOL || sdts[0] != sdts[1]) {
            return FailCtx(ctx, "ComputeBrick: comparison requires matching operand dtypes and BOOL result");
        }
        static constexpr const char *kTests[6] = {" == 0", " != 0", " < 0", " <= 0", " > 0", " >= 0"};
        ctx.flags.compare = true;
        rhs = mk_good(cmp + kTests[op - TENZZA_EOP_EQUAL]);
        break;
    }
    case TENZZA_EOP_ADD:
    case TENZZA_EOP_SUBTRACT:
    case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE:
    case TENZZA_EOP_INT_DIV:
    case TENZZA_EOP_MOD:
        if (op == TENZZA_EOP_INT_DIV && is_flt) {
            return FailCtx(ctx, "ComputeBrick: INT_DIV unsupported on floating-point dtype");
        }
        if (is_flt) {
            if (op == TENZZA_EOP_DIVIDE) {
                ctx.flags.canonical_nan = true;
                ctx.flags.float_bits = true;
                const string l_dbl = (sdts[0] == TENZZA_DTYPE_I128) ? ("wideToDouble(" + left + ")") : ("double(" + left + ")");
                const string r_dbl = (sdts[1] == TENZZA_DTYPE_I128) ? ("wideToDouble(" + right + ")") : ("double(" + right + ")");
                rhs = mk_good(ctx.dialect.CanonicalizeNaNExpr(
                    dt, type + "(" + l_dbl + ") / " + type + "(" + r_dbl + ")"));
            } else if (op == TENZZA_EOP_MOD) {
                if (sdts[0] != dt || sdts[1] != dt) {
                    return FailCtx(ctx, "ComputeBrick: float MOD requires matching operand dtypes");
                }
                rhs = "(" + right + " == 0) ? " + null_v + " : " +
                      mk_good(string(dt == TENZZA_DTYPE_F32 ? "fmodf(" : "fmod(") + left + ", " + right + ")");
            } else {
                if (sdts[0] != dt || sdts[1] != dt) {
                    return FailCtx(ctx, "ComputeBrick: float arithmetic requires matching operand dtypes");
                }
                const string bop = (op == TENZZA_EOP_ADD) ? " + " : (op == TENZZA_EOP_SUBTRACT ? " - " : " * ");
                rhs = mk_good(left + bop + right);
            }
        } else if (is_wide) {
            if (sdts[0] != TENZZA_DTYPE_I128 || sdts[1] != TENZZA_DTYPE_I128) {
                return FailCtx(ctx, "ComputeBrick: I128 arithmetic requires I128 operands");
            }
            ctx.flags.decimal = true;
            if (op == TENZZA_EOP_ADD || op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_MULTIPLY) {
                rhs = "fixed<Wide>(" + code + ", " + left + ", " + right + ", 0, 0)";
            } else {
                rhs = "int128DivMod(" + left + ", " + right + ", " +
                      string(op == TENZZA_EOP_MOD ? "true" : "false") + ")";
            }
        } else {
            if (sdts[0] != dt || sdts[1] != dt) {
                return FailCtx(ctx, "ComputeBrick: integer arithmetic requires matching operand dtypes");
            }
            // Strictly honor exact result_dtype width for narrow/64-bit checked arithmetic.
            ctx.flags.int_arith = true;
            rhs = "arithmetic<" + type + ", " + code + ">(static_cast<" + type + ">(" + left +
                  "), static_cast<" + type + ">(" + right + "))";
        }
        break;
    case TENZZA_EOP_DECIMAL_ADD:
    case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY:
    case TENZZA_EOP_DECIMAL_DIV:
    case TENZZA_EOP_DECIMAL128_ADD:
    case TENZZA_EOP_DECIMAL128_SUB:
    case TENZZA_EOP_DECIMAL128_MUL:
    case TENZZA_EOP_DECIMAL128_DIV: {
        const bool is_div = (op == TENZZA_EOP_DECIMAL_DIV || op == TENZZA_EOP_DECIMAL128_DIV);
        const bool is_d128 = (op >= TENZZA_EOP_DECIMAL128_ADD && op <= TENZZA_EOP_DECIMAL128_MUL) ||
                             (op == TENZZA_EOP_DECIMAL128_DIV);
        if (is_d128) {
            if (dt != TENZZA_DTYPE_I128 ||
                (sdts[0] != TENZZA_DTYPE_I64 && sdts[0] != TENZZA_DTYPE_I128) ||
                (sdts[1] != TENZZA_DTYPE_I64 && sdts[1] != TENZZA_DTYPE_I128) ||
                ins.aux_u8 > 38u) {
                return FailCtx(ctx, "ComputeBrick: DECIMAL128 op requires I128 result and I64/I128 operands");
            }
        } else {
            if ((dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_I128) ||
                sdts[0] != dt || sdts[1] != dt) {
                return FailCtx(ctx, "ComputeBrick: DECIMAL op requires matching I32/I64/I128 operands and result");
            }
        }
        ctx.flags.decimal = true;
        const int act = is_div ? 6 : (3 + int(op - (is_d128 ? TENZZA_EOP_DECIMAL128_ADD : TENZZA_EOP_DECIMAL_ADD)));
        const uint32_t w = is_wide
                               ? (ins.aux_u8 ? uint32_t(ins.aux_u8) : 38u)
                               : ResolveDecimalWidthLocal(ins.aux_u8, is_div ? 0LL : ins.imm_i64,
                                                          dt == TENZZA_DTYPE_I32 ? 9u : 18u);
        if (w > 38u) return FailCtx(ctx, "ComputeBrick: DECIMAL width > 38");
        const int64_t sh = is_div ? std::clamp<int64_t>(ins.imm_i64, -39LL, 39LL) : 0LL;
        rhs = "fixed<" + type + ">(" + to_string(act) + ", Wide(" + left + "), Wide(" + right +
              "), " + to_string(w) + ", " + to_string(sh) + ")";
        break;
    }
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC: {
        if (sdts[0] != dt ||
            (dt != TENZZA_DTYPE_I16 && dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64 &&
             dt != TENZZA_DTYPE_I128)) {
            return FailCtx(ctx, "ComputeBrick: DECIMAL_ROUND/TRUNC requires matching I16/I32/I64/I128 dtype");
        }
        if (use == 1u && ins.const_slot_idx == kStageNoSlot) {
            return FailCtx(ctx, "ComputeBrick: DECIMAL_ROUND/TRUNC missing const_slot_idx");
        }
        ctx.flags.decimal = true;
        uint32_t w = ins.aux_u8 ? uint32_t(ins.aux_u8)
                                : (is_wide ? 38u : (dt == TENZZA_DTYPE_I16 ? 4u : (dt == TENZZA_DTYPE_I32 ? 9u : 18u)));
        const uint32_t max_w = is_wide ? 38u : 18u;
        if (w > max_w) w = max_w;
        rhs = "quantize<" + type + ">(Wide(" + left + "), " + opt_arg(64) + ", " + to_string(w) +
              ", " + to_string(uint32_t(ins.imm_u64)) + "u, " + to_string(uint32_t(ins.imm_u64 >> 32u)) +
              "u, " + (op == TENZZA_EOP_DECIMAL_ROUND ? "true" : "false") + ")";
        break;
    }
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_TRY_CAST:
        if (op == TENZZA_EOP_TRY_CAST && ins.aux_u8 != 0u) {
            return FailCtx(ctx, "ComputeBrick: temporal TRY_CAST (aux_u8 != 0) unsupported");
        }
        if ((ins.flags & expr::cast::kLogicalCast) != 0u) {
            if (is_wide || sdts[0] == TENZZA_DTYPE_I128) {
                return FailCtx(ctx, "ComputeBrick: logical cast unsupported on I128");
            }
            if (!expr::cast::ValidSpec(ins.imm_u64, static_cast<uint8_t>(sdts[0]),
                                       static_cast<uint8_t>(dt))) {
                return FailCtx(ctx, "ComputeBrick: invalid logical cast spec");
            }
            const auto sp = expr::cast::Decode(ins.imm_u64);
            if (sp.src == expr::cast::INTERVAL_KEY || sp.dst == expr::cast::INTERVAL_KEY) {
                return FailCtx(ctx, "ComputeBrick: INTERVAL_KEY logical cast unsupported");
            }
            ctx.flags.logical_casts = true;
            rhs = "convertLogical<" + type + ">(" + left + ", " + to_string(ins.imm_u64) + "ULL, " +
                  to_string(sdts[0]) + ", " + to_string(dt) + ", " +
                  (op == TENZZA_EOP_TRY_CAST ? "true" : "false") + ")";
        } else if (dt == TENZZA_DTYPE_BOOL) {
            rhs = mk_good(left + " != 0");
        } else if (is_wide) {
            if (IsFloatDType(sdts[0])) {
                return FailCtx(ctx, "ComputeBrick: float -> I128 cast unsupported");
            }
            ctx.flags.wide = true;
            rhs = mk_good(left);
        } else if (sdts[0] == TENZZA_DTYPE_I128) {
            ctx.flags.wide = true;
            if (is_flt) {
                rhs = mk_good("wideToDouble(" + left + ")");
            } else {
                ctx.flags.limits = true;
                rhs = "(" + left + " < Wide(lower<" + type + ">()) || " + left + " > Wide(upper<" +
                      type + ">())) ? " + (op == TENZZA_EOP_CAST ? fail_v : null_v) + " : " +
                      mk_good(left);
            }
        } else {
            ctx.flags.casts = true;
            rhs = "convert<" + type + ">(" + left + (op == TENZZA_EOP_CAST ? ", true)" : ", false)");
        }
        break;
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
        if (sdts[0] != dt) {
            return FailCtx(ctx, "ComputeBrick: NEG/ABS operand dtype mismatch");
        }
        if (is_flt) {
            rhs = mk_good(op == TENZZA_EOP_NEG
                              ? ("-" + left)
                              : (string(dt == TENZZA_DTYPE_F32 ? "fabsf(" : "fabs(") + left + ")"));
        } else if (IsUnsignedIntDType(dt)) {
            if (op == TENZZA_EOP_NEG) {
                return FailCtx(ctx, "ComputeBrick: NEG unsupported on unsigned integer");
            }
            rhs = first;
        } else if (is_wide) {
            ctx.flags.wide = true;
            rhs = "(" + left + " == Wide(Bits(1) << 127)) ? " + fail_v + " : " +
                  mk_good(op == TENZZA_EOP_NEG
                              ? ("Wide(Bits(0) - Bits(" + left + "))")
                              : ("(" + left + " < 0 ? Wide(Bits(0) - Bits(" + left + ")) : " + left + ")"));
        } else {
            ctx.flags.limits = true;
            rhs = "(" + left + " == static_cast<" + type + ">(lower<" + type + ">())) ? " + fail_v +
                  " : " +
                  mk_good(op == TENZZA_EOP_NEG
                              ? ("static_cast<" + type + ">(-Int(" + left + "))")
                              : ("static_cast<" + type + ">(Int(" + left + ") < 0 ? -Int(" + left +
                                 ") : Int(" + left + "))"));
        }
        break;
    case TENZZA_EOP_FLOOR:
    case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_SQRT:
    case TENZZA_EOP_POW:
    case TENZZA_EOP_LN:
    case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP: {
        const bool float_only = (op >= TENZZA_EOP_SQRT);
        if (float_only) {
            if (!is_flt || sdts[0] != dt || (op == TENZZA_EOP_POW && sdts[1] != dt)) {
                return FailCtx(ctx, "ComputeBrick: SQRT/POW/LN/LOG10/EXP requires matching floating-point dtype");
            }
        } else if (!IsNumeric64DType(dt) || sdts[0] != dt) {
            return FailCtx(ctx, "ComputeBrick: FLOOR/CEIL/TRUNC requires matching numeric64 dtype");
        }
        static constexpr const char *kFns[10] = {
            "floor", "ceil", "trunc", "", "", "sqrt", "pow", "log", "log10", "exp"};
        string fn = kFns[op - TENZZA_EOP_FLOOR];
        if (dt == TENZZA_DTYPE_F32) fn += "f";
        rhs = is_flt ? mk_good(fn + "(" + left + (op == TENZZA_EOP_POW ? (", " + right) : "") + ")")
                     : first;
        if (op == TENZZA_EOP_SQRT) rhs = "(" + left + " < 0) ? " + fail_v + " : (" + rhs + ")";
        if (op == TENZZA_EOP_LN || op == TENZZA_EOP_LOG10) {
            rhs = "(" + left + " <= 0) ? " + fail_v + " : (" + rhs + ")";
        }
        break;
    }
    case TENZZA_EOP_SIGN:
        rhs = mk_good("(" + left + " > 0) - (" + left + " < 0)");
        break;
    case TENZZA_EOP_ROUND:
        if (use == 1u && ins.const_slot_idx == kStageNoSlot) {
            return FailCtx(ctx, "ComputeBrick: ROUND missing const_slot_idx");
        }
        if (is_wide || sdts[0] == TENZZA_DTYPE_I128) {
            return FailCtx(ctx, "ComputeBrick: ROUND unsupported on I128");
        }
        ctx.flags.rounding = true;
        rhs = mk_good("roundedValue(" + left + ", " + opt_arg(400) + ")");
        break;
    case TENZZA_EOP_BIT_AND:
        if (is_wide) return FailCtx(ctx, "ComputeBrick: BIT_AND unsupported on I128");
        rhs = mk_good("(" + left + " & " + right + ")");
        break;
    case TENZZA_EOP_BIT_OR:
        if (is_wide) return FailCtx(ctx, "ComputeBrick: BIT_OR unsupported on I128");
        rhs = mk_good("(" + left + " | " + right + ")");
        break;
    case TENZZA_EOP_BIT_XOR:
        if (is_wide) return FailCtx(ctx, "ComputeBrick: BIT_XOR unsupported on I128");
        rhs = mk_good("(" + left + " ^ " + right + ")");
        break;
    case TENZZA_EOP_BIT_NOT:
        if (is_wide) return FailCtx(ctx, "ComputeBrick: BIT_NOT unsupported on I128");
        rhs = mk_good("~" + left);
        break;
    case TENZZA_EOP_BIT_SHL:
    case TENZZA_EOP_BIT_SHR: {
        if (is_wide || sdts[0] == TENZZA_DTYPE_I128 || sdts[1] == TENZZA_DTYPE_I128) {
            return FailCtx(ctx, "ComputeBrick: BIT_SHL/SHR unsupported on I128");
        }
        const string past = "(Word(" + right + ") >= 8u * sizeof(" + type + "))";
        if (op == TENZZA_EOP_BIT_SHR) {
            rhs = mk_good(past + " ? 0 : (" + left + " >> " + right + ")");
        } else {
            ctx.flags.limits = true;
            string neg_cond;
            if (!IsUnsignedIntDType(sdts[0])) neg_cond = "(" + left + " < 0)";
            if (!IsUnsignedIntDType(sdts[1])) {
                if (!neg_cond.empty()) neg_cond += " || ";
                neg_cond += "(" + right + " < 0)";
            }
            const string shl_body =
                "(!" + left + ") ? " + mk_good("0") + " : ((" + past + " || (Word(" + left +
                ") > (upper<" + type + ">() >> " + right + "))) ? " + fail_v + " : " +
                mk_good("Word(" + left + ") << " + right) + ")";
            rhs = neg_cond.empty() ? shl_body : ("((" + neg_cond + ") ? " + fail_v + " : (" + shl_body + "))");
        }
        break;
    }
    case TENZZA_EOP_EPOCH_MS:
        if (!IsUnsignedIntDType(sdts[0])) ctx.flags.magnitude = true;
        rhs = "(" + string(IsUnsignedIntDType(sdts[0]) ? "Word(" : "magnitude(") + left +
              ") > 9223372036854775ULL) ? " + fail_v + " : " + mk_good("Int(" + left + ") * 1000LL");
        break;
    case TENZZA_EOP_MAKE_DATE:
        ctx.flags.calendar = true;
        rhs = "makeDate<" + type + ">(" + left + ", " + right + ", " + vals[2] + ")";
        if (sdts[0] == TENZZA_DTYPE_U64) {
            rhs = "(" + left + " > 6000000ULL) ? " + fail_v + " : (" + rhs + ")";
        }
        break;
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        if (use == 1u && ins.const_slot_idx == kStageNoSlot) {
            return FailCtx(ctx, "ComputeBrick: ADD_MONTHS_INTERVAL missing const_slot_idx");
        }
        ctx.flags.calendar = true;
        rhs = "temporal<" + type + ">(" + code + ", " + left + ", " + opt_arg(0) + ")";
        if (use > 1u && sdts[1] == TENZZA_DTYPE_U64) {
            rhs = "(" + right + " > 9223372036854775807ULL) ? " + fail_v + " : (" + rhs + ")";
        }
        break;
    default:
        if (!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
            !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) {
            return FailCtx(ctx, "ComputeBrick: unsupported opcode " + to_string(op));
        }
        ctx.flags.calendar = true;
        rhs = "temporal<" + type + ">(" + code + ", " + left + ")";
        break;
    }

    if (strict) {
        rhs = "(" + valid + ") ? (" + rhs + ") : " + null_v;
    }
    if (!failed.empty()) {
        rhs = "depend((" + rhs + "), (" + failed + "))";
    }

    const string dst_name = "r" + to_string(ins.dst_reg);
    out += indent + "const auto " + dst_name + " = " + rhs + ";\n";
    ctx.reg_emitted[ins.dst_reg] = true;
    ctx.reg_dtype[ins.dst_reg] = dt;
    return true;
}

bool ComputeBrick::EmitExprCone(BrickEmitContext &ctx,
                                uint8_t target_reg,
                                const std::string &indent,
                                std::string &out) {
    if (target_reg >= kStageMaxRegs) {
        return FailCtx(ctx, "ComputeBrick::EmitExprCone: target_reg out of range");
    }
    if (ctx.reg_emitted[target_reg]) {
        return true;
    }

    const std::size_t n_ins = ctx.ir.instrs.size();
    std::vector<uint8_t> need_pc(n_ins, 0u);
    std::vector<uint8_t> worklist;
    worklist.push_back(target_reg);

    while (!worklist.empty()) {
        const uint8_t reg = worklist.back();
        worklist.pop_back();
        if (reg >= kStageMaxRegs) {
            return FailCtx(ctx, "ComputeBrick::EmitExprCone: operand reg out of range");
        }
        if (ctx.reg_emitted[reg]) continue;
        const int32_t pc = ctx.reg_def_pc[reg];
        if (pc < 0 || static_cast<std::size_t>(pc) >= n_ins) {
            return FailCtx(ctx, "ComputeBrick::EmitExprCone: undefined SSA register r" + to_string(reg));
        }
        if (need_pc[static_cast<std::size_t>(pc)] != 0u) continue;
        need_pc[static_cast<std::size_t>(pc)] = 1u;

        const auto &ins = ctx.ir.instrs[static_cast<std::size_t>(pc)];
        const uint8_t mask = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
        if ((mask & 1u) != 0u && ins.src0_reg < kStageMaxRegs && !ctx.reg_emitted[ins.src0_reg]) {
            worklist.push_back(ins.src0_reg);
        }
        if ((mask & 2u) != 0u && ins.src1_reg < kStageMaxRegs && !ctx.reg_emitted[ins.src1_reg]) {
            worklist.push_back(ins.src1_reg);
        }
        if ((mask & 4u) != 0u && ins.src2_reg < kStageMaxRegs && !ctx.reg_emitted[ins.src2_reg]) {
            worklist.push_back(ins.src2_reg);
        }
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.load_id < ctx.ir.col_loads.Size()) {
            const auto &col = ctx.ir.col_loads.entries[ins.load_id];
            if (col.source_kind == StageSourceKind::INDEXED_GATHER &&
                col.index_reg < kStageMaxRegs && !ctx.reg_emitted[col.index_reg]) {
                worklist.push_back(col.index_reg);
            }
        }
    }

    // Ascending instruction index is guaranteed topological on validated SSA StageIR.
    for (std::size_t pc = 0u; pc < n_ins; ++pc) {
        if (need_pc[pc] == 0u) continue;
        if (!EmitExprInstr(ctx, pc, indent, out)) {
            return false;
        }
    }
    return true;
}

} // namespace tenzza::jit
