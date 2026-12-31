// SPDX-License-Identifier: Apache-2.0
// Composable SourceBrick, FilterBrick, and ComputeBrick emitters over DialectOps.
// Pure host C++20/C++23: zero CUDA/HIP/Metal runtime headers.

#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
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

constexpr bool IsInt64OrNarrowerDType(int32_t dt) noexcept {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt);
}

constexpr bool IsNumeric64DType(int32_t dt) noexcept {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt) || IsFloatDType(dt);
}

template <class Fn>
void ForEachStageRootReg(const StageIR &ir, Fn &&fn) {
    for (const auto &f : ir.filters)
        if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::EXPR_PRED) fn(static_cast<uint8_t>(f.pred_reg));
    for (const auto &p : ir.probes) {
        for (uint8_t k = 0u; k < p.num_keys; ++k) fn(p.key_regs[k]);
        if (p.residual_pred_reg < kStageMaxRegs) fn(p.residual_pred_reg);
    }
    const auto &s = ir.sink;
    if (s.kind == StageKind::EXPR_PROJECT || (s.kind == StageKind::POST_AGG_FINALIZE && s.post_agg_topk == 0u))
        for (uint8_t i = 0u; i < s.num_project_cols; ++i) fn(s.project_regs[i]);
    else if (s.kind == StageKind::AGG_UNGROUPED || s.kind == StageKind::AGG_GROUPED || s.kind == StageKind::MULTI_SINK) {
        for (uint8_t k = 0u; k < s.num_keys; ++k) fn(s.key_regs[k]);
        for (uint8_t a = 0u; a < s.num_aggs; ++a) if (s.aggs[a].has_val != 0u) fn(s.aggs[a].val_reg);
    } else if (s.kind == StageKind::TOPN_BLOCK || (s.kind == StageKind::POST_AGG_FINALIZE && s.post_agg_topk != 0u))
        for (uint8_t k = 0u; k < s.num_order_keys; ++k) fn(s.order_keys[k].key_reg);
    else if (s.kind == StageKind::RADIX_SCATTER)
        for (uint8_t k = 0u; k < s.num_hash_keys; ++k) fn(s.hash_key_regs[k]);
}

void EmitSsaBitsetInit(const DialectOps &dialect, const StageSsaBitsetPlan &plan, std::size_t pc, const string &indent, string &out) {
    const string id = to_string(pc), n = to_string(plan.const_slots.size());
    string arr = "{";
    for (std::size_t i = 0u; i < plan.const_slots.size(); ++i) { if (i) arr += ", "; arr += to_string(plan.const_slots[i]) + "u"; }
    const char *q = (dialect.Kind() == DialectKind::METAL) ? "const " : "constexpr ";
    out += indent + q + "uint16_t sbs" + id + "_slots[" + n + "] = " + arr + "};\n";
    out += indent + "const InBitset64 sbs" + id + " = buildInBitset<" + dialect.ScalarTypeName(plan.lhs_dtype) +
           ">(d_consts, sbs" + id + "_slots, " + n + "u);\n";
}

void EmitConstDivInit(const DialectOps &dialect, const StageConstDivPlan &plan, std::size_t pc, const string &indent, string &out) {
    const string id = to_string(pc), slot = to_string(plan.const_slot);
    if (!plan.is_128) {
        out += indent + "const FastDivU64 fdiv" + id + " = makeFastDivInt<" + dialect.ScalarTypeName(plan.rhs_dtype) + ">(d_consts[" + slot + "u]);\n";
    } else {
        const string rhs_w = (plan.rhs_dtype == TENZZA_DTYPE_I128)
            ? ("Wide((Bits(d_consts[" + to_string(uint32_t(plan.const_slot) + 1u) + "u]) << 64u) | Bits(d_consts[" + slot + "u]))")
            : ("Wide(static_cast<" + dialect.ScalarTypeName(plan.rhs_dtype) + ">(d_consts[" + slot + "u]))");
        out += indent + "const FastDivU128 fdiv" + id + " = makeFastDivI128(" + rhs_w + ", " + to_string(plan.shift) + ");\n";
    }
}

void EmitCompRawDecode(BrickEmitContext &ctx, int32_t dtype, const string &type, const string &id, const string &indent, string &out) {
    if (dtype == TENZZA_DTYPE_BOOL) out += indent + "const Byte c" + id + "_v = (c" + id + "_raw != 0ULL) ? Byte(1) : Byte(0);\n";
    else if (dtype == TENZZA_DTYPE_F32) { ctx.flags.float_bits = true; out += indent + "const float c" + id + "_v = " + ctx.dialect.BitsToFloatExpr("(c" + id + "_raw & 0xFFFFFFFFULL)") + ";\n"; }
    else if (dtype == TENZZA_DTYPE_F64) { ctx.flags.float_bits = true; out += indent + "const double c" + id + "_v = " + ctx.dialect.BitsToDoubleExpr("c" + id + "_raw") + ";\n"; }
    else out += indent + "const " + type + " c" + id + "_v = static_cast<" + type + ">(c" + id + "_raw);\n";
}

inline string ConstDevPtr(const DialectOps &d, const string &t) {
    return (d.Kind() == DialectKind::METAL) ? ("const device " + t + "*") : ("const " + t + "*");
}

void EmitFlatTypedValue(BrickEmitContext &ctx, int32_t dtype, const string &type, const string &id,
                        const string &row_expr, bool guarded, const string &indent, string &out) {
    if (dtype == TENZZA_DTYPE_I128) {
        ctx.flags.wide = true;
        const string le = "loadWideRaw(d_cols->d_flat[" + id + "u].data, " + row_expr + ")";
        out += indent + "const Wide c" + id + "_v = " + (guarded ? ("c" + id + "_ok ? " + le + " : Wide(0)") : le) + ";\n";
    } else if (dtype == TENZZA_DTYPE_BOOL) {
        const string le = "static_cast<Byte>(static_cast<" + ConstDevPtr(ctx.dialect, "Byte") + ">(d_cols->d_flat[" + id + "u].data)[" + row_expr + "] != 0u)";
        out += indent + "const Byte c" + id + "_v = " + (guarded ? ("c" + id + "_ok ? " + le + " : Byte(0)") : le) + ";\n";
    } else {
        const string le = "static_cast<" + ConstDevPtr(ctx.dialect, type) + ">(d_cols->d_flat[" + id + "u].data)[" + row_expr + "]";
        out += indent + "const " + type + " c" + id + "_v = " + (guarded ? ("c" + id + "_ok ? " + le + " : static_cast<" + type + ">(0)") : le) + ";\n";
    }
}

bool ColIsProvenNonNull(const BrickEmitContext &ctx, uint16_t lid) noexcept {
    if (lid >= ctx.ir.col_loads.Size()) return false;
    const auto &c = ctx.ir.col_loads.entries[lid];
    if (c.source_kind == StageSourceKind::ROW_ID_ARANGE) return true;
    if (c.source_kind == StageSourceKind::INDEXED_GATHER) return false;
    return c.has_nulls == 0u || c.proven_non_null != 0u;
}

void CollectReachablePcs(const BrickEmitContext &ctx, std::vector<uint8_t> &need_pc) {
    const std::size_t n_ins = ctx.ir.instrs.size();
    need_pc.assign(n_ins, 0u);
    std::vector<uint8_t> wl;
    auto push = [&](uint8_t r) { if (r < kStageMaxRegs) wl.push_back(r); };
    ForEachStageRootReg(ctx.ir, push);
    while (!wl.empty()) {
        const int32_t pc = ctx.reg_def_pc[wl.back()]; wl.pop_back();
        if (pc < 0 || static_cast<std::size_t>(pc) >= n_ins || need_pc[static_cast<std::size_t>(pc)] != 0u) continue;
        need_pc[static_cast<std::size_t>(pc)] = 1u;
        const int32_t bi = ctx.ssa_bitset_idx[static_cast<std::size_t>(pc)];
        if (bi >= 0) { push(ctx.ssa_bitsets[static_cast<std::size_t>(bi)].lhs_reg); continue; }
        const auto &ins = ctx.ir.instrs[static_cast<std::size_t>(pc)];
        if (ctx.const_div_idx[static_cast<std::size_t>(pc)] >= 0) { push(ins.src0_reg); continue; }
        const uint8_t m = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
        if ((m & 1u) != 0u) push(ins.src0_reg);
        if ((m & 2u) != 0u) push(ins.src1_reg);
        if ((m & 4u) != 0u) push(ins.src2_reg);
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.load_id < ctx.ir.col_loads.Size() &&
            ctx.ir.col_loads.entries[ins.load_id].source_kind == StageSourceKind::INDEXED_GATHER) {
            push(ctx.ir.col_loads.entries[ins.load_id].index_reg);
        }
    }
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

void EmitInlineInListBitsetBuild(const StageInListSpec &il, std::size_t idx, const string &indent, string &out) {
    const string k = to_string(idx), bslot = to_string(il.const_base_slot), nval = to_string(il.num_values);
    const string btype = IsSignedIntDType(il.dtype) ? "Int" : "Word";
    const string v0 = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u]");
    const string vj = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u + _ilj]");
    out += indent + btype + " in" + k + "_base = " + v0 + ";\n" + indent +
           "for (uint32_t _ilj = 1u; _ilj < " + nval + "u; ++_ilj) { const " + btype + " _ilv = " + vj + "; if (_ilv < in" + k + "_base) in" + k + "_base = _ilv; }\n" + indent +
           "Word in" + k + "_mask = 0ULL;\n" + indent +
           "for (uint32_t _ilj = 0u; _ilj < " + nval + "u; ++_ilj) { const Word _ilo = Word(" + vj + ") - Word(in" + k + "_base); if (_ilo < 64ULL) in" + k + "_mask |= (1ULL << _ilo); }\n";
}

} // namespace

uint32_t EstimateStageCompCacheSmemBytes(const StageCompEmitConfig &cfg) noexcept {
    if (cfg.smem_comp == 0u) return 0u;
    const bool has_dfor = (cfg.num_dfor > 0u), need_bp_any = cfg.need_bp || has_dfor;
    uint32_t bytes = cfg.smem_comp * 96u + 32u;
    if (cfg.need_rle) bytes += (cfg.smem_comp < (has_dfor ? 2u : 3u) ? cfg.smem_comp : (has_dfor ? 2u : 3u)) * (has_dfor ? 256u : 512u) * 10u + cfg.smem_comp * 24u + 32u;
    if (need_bp_any) bytes += (has_dfor ? 512u : 1024u) * 4u + cfg.smem_comp * 32u + 32u;
    if (has_dfor) { const uint32_t nd = (cfg.num_dfor <= 4u) ? cfg.num_dfor : 4u; bytes += (nd + 1u) * 2048u + nd * 16u + cfg.smem_comp + 16u; }
    return bytes;
}

BrickEmitContext::BrickEmitContext(const StageIR &stage_ir, const DialectOps &dialect_ops)
    : ir(stage_ir), dialect(dialect_ops),
      col_loaded(stage_ir.col_loads.Size(), false), reg_emitted(kStageMaxRegs, false),
      reg_dtype(kStageMaxRegs, -1), reg_def_pc(kStageMaxRegs, -1),
      reg_non_null(kStageMaxRegs, false), reg_explicit_non_null(kStageMaxRegs, false), reg_can_fail(kStageMaxRegs, true),
      comp_slots(stage_ir.col_loads.Size(), kStageInvalidLoadId), in_list_bitset_ready(stage_ir.in_lists.size(), false),
      ssa_bitset_idx(stage_ir.instrs.size(), -1), const_div_idx(stage_ir.instrs.size(), -1),
      sections(), flags(sections.prelude_flags), row_var("r") {
    if (!ir.inline_str_preds.empty()) flags.inline_str_pred_struct = true;
    for (std::size_t i = 0u; i < ir.col_loads.Size(); ++i) {
        if (ir.col_loads.entries[i].source_kind == StageSourceKind::FIXED_COMP_REF) {
            comp_slots[i] = static_cast<uint16_t>(num_comp_cols++);
        }
    }
    const uint32_t primary_comp = num_comp_cols;
    for (std::size_t i = 0u; i < ir.col_loads.Size(); ++i) {
        const auto &e = ir.col_loads.entries[i];
        if (e.source_kind == StageSourceKind::INDEXED_GATHER &&
            static_cast<StageSourceKind>(e.gather_target_kind) == StageSourceKind::FIXED_COMP_REF) {
            comp_slots[i] = static_cast<uint16_t>(num_comp_cols++);
        }
    }
    smem_comp_cols = (primary_comp < kStageSmemCompCap) ? primary_comp : kStageSmemCompCap;
    use_comp_cache = (smem_comp_cols > 0u);
    if (num_comp_cols > 0u) {
        flags.comp_cache = true;
        uint8_t agg_mask = 0u; bool any_unknown = false, any_null = false; uint32_t num_dfor = 0u, dfor_mask = 0u;
        const uint32_t max_dfor =
            ((ir.kind == StageKind::AGG_GROUPED && ir.sink.agg_mode == StageAggMode::SMEM_HASH) ||
             ir.kind == StageKind::TOPN_BLOCK || ir.kind == StageKind::POST_AGG_FINALIZE ||
             ir.kind == StageKind::MULTI_SINK) ? 2u : 4u;
        for (std::size_t i = 0u; i < ir.col_loads.Size(); ++i) {
            if (comp_slots[i] == kStageInvalidLoadId) continue;
            const auto &e = ir.col_loads.entries[i];
            any_null |= (e.has_nulls != 0u);
            if (e.comp_enc_mask == 0u) { any_unknown = true; agg_mask |= 0x1Fu; } else agg_mask |= e.comp_enc_mask;
            if (e.source_kind == StageSourceKind::FIXED_COMP_REF && comp_slots[i] < smem_comp_cols &&
                (e.comp_enc_mask == 0u || (e.comp_enc_mask & kStageCompEncDeltaFor) != 0u) && num_dfor < max_dfor) { dfor_mask |= (1u << comp_slots[i]); ++num_dfor; }
        }
        flags.comp_cfg = {num_comp_cols, smem_comp_cols, num_dfor, dfor_mask,
                          (agg_mask & kStageCompEncConst) != 0u, (agg_mask & kStageCompEncRle) != 0u,
                          (agg_mask & (kStageCompEncBp | kStageCompEncDeltaFor)) != 0u || (num_dfor > 0u),
                          any_unknown || ((agg_mask & kStageCompEncDeltaFor) != 0u),
                          (agg_mask & kStageCompEncByteSplit) != 0u, (agg_mask & kStageCompEncUncomp) != 0u, any_null, false};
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
            reg_dtype[p.out_build_rid_reg] = (p.kind == StageProbeKind::MARK) ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I32;
            reg_can_fail[p.out_build_rid_reg] = false;
            if (p.kind == StageProbeKind::UNIQUE_INNER) reg_non_null[p.out_build_rid_reg] = true;
        }
        if (p.cand_rid_reg < kStageMaxRegs) {
            reg_dtype[p.cand_rid_reg] = TENZZA_DTYPE_I32;
            reg_can_fail[p.cand_rid_reg] = false;
            reg_non_null[p.cand_rid_reg] = true;
        }
    }

    // 1. General SSA IN / NOT IN / NOT(IN) recognition (fan-out & 3VL safe).
    std::array<uint32_t, kStageMaxRegs> reg_uses{};
    auto add_use = [&](uint8_t r) { if (r < kStageMaxRegs) ++reg_uses[r]; };
    for (const auto &ins : ir.instrs) {
        const uint8_t m = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
        if ((m & 1u) != 0u) add_use(ins.src0_reg);
        if ((m & 2u) != 0u) add_use(ins.src1_reg);
        if ((m & 4u) != 0u) add_use(ins.src2_reg);
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.load_id < ir.col_loads.Size() &&
            ir.col_loads.entries[ins.load_id].source_kind == StageSourceKind::INDEXED_GATHER) {
            add_use(ir.col_loads.entries[ins.load_id].index_reg);
        }
    }
    ForEachStageRootReg(ir, add_use);

    std::vector<uint8_t> absorbed(ir.instrs.size(), 0u);
    auto collect_chain = [&](auto &&self, uint8_t reg, bool root, uint8_t comb, uint8_t cmp,
                             uint8_t &lr, int32_t &ldt, std::vector<uint16_t> &slots,
                             bool &has_null, std::vector<std::size_t> &pcs) -> bool {
        if (reg >= kStageMaxRegs) return false;
        const int32_t pc = reg_def_pc[reg];
        if (pc < 0 || absorbed[static_cast<std::size_t>(pc)] || (!root && reg_uses[reg] != 1u)) return false;
        const auto &ins = ir.instrs[static_cast<std::size_t>(pc)];
        if (ins.opcode == comb) {
            if (!root) pcs.push_back(static_cast<std::size_t>(pc));
            return self(self, ins.src0_reg, false, comb, cmp, lr, ldt, slots, has_null, pcs) &&
                   self(self, ins.src1_reg, false, comb, cmp, lr, ldt, slots, has_null, pcs);
        }
        if (ins.opcode != cmp || ins.src0_reg >= kStageMaxRegs || ins.src1_reg >= kStageMaxRegs) return false;
        const int32_t p0 = reg_def_pc[ins.src0_reg], p1 = reg_def_pc[ins.src1_reg];
        if (p0 < 0 || p1 < 0) return false;
        const auto &i0 = ir.instrs[static_cast<std::size_t>(p0)], &i1 = ir.instrs[static_cast<std::size_t>(p1)];
        const bool c1 = (i1.opcode == TENZZA_EOP_CONSTANT && i0.opcode != TENZZA_EOP_CONSTANT);
        const bool c0 = (i0.opcode == TENZZA_EOP_CONSTANT && i1.opcode != TENZZA_EOP_CONSTANT);
        if (!c0 && !c1) return false;
        const uint8_t lhs = c1 ? ins.src0_reg : ins.src1_reg;
        const auto &ci = c1 ? i1 : i0;
        const int32_t dt = reg_dtype[lhs];
        if (!IsInt64OrNarrowerDType(dt) || static_cast<int32_t>(ci.result_dtype) != dt) return false;
        if (lr == kStageNoReg) { lr = lhs; ldt = dt; } else if (lr != lhs || ldt != dt) return false;
        if ((ci.flags & kStageInstrFlagConstNull) != 0u) has_null = true;
        else if (ci.const_slot_idx == kStageNoSlot || slots.size() >= kStageMaxInListValues) return false;
        else slots.push_back(ci.const_slot_idx);
        if (!root) pcs.push_back(static_cast<std::size_t>(pc));
        return true;
    };

    for (std::size_t idx = ir.instrs.size(); idx > 0u; --idx) {
        const std::size_t pc = idx - 1u;
        if (absorbed[pc]) continue;
        const auto &ins = ir.instrs[pc];
        bool neg = false; uint8_t target = ins.dst_reg; std::vector<std::size_t> pcs;
        if (ins.opcode == TENZZA_EOP_NOT && ins.src0_reg < kStageMaxRegs && reg_uses[ins.src0_reg] == 1u) {
            const int32_t cpc = reg_def_pc[ins.src0_reg];
            if (cpc >= 0 && !absorbed[static_cast<std::size_t>(cpc)] && ir.instrs[static_cast<std::size_t>(cpc)].opcode == TENZZA_EOP_OR) {
                neg = true; target = ins.src0_reg; pcs.push_back(static_cast<std::size_t>(cpc));
            }
        }
        const int32_t tpc = (target < kStageMaxRegs) ? reg_def_pc[target] : -1;
        if (tpc < 0) continue;
        const uint8_t top = ir.instrs[static_cast<std::size_t>(tpc)].opcode;
        if ((top != TENZZA_EOP_OR && top != TENZZA_EOP_AND) || (neg && top != TENZZA_EOP_OR)) continue;
        uint8_t lr = kStageNoReg; int32_t ldt = -1; std::vector<uint16_t> slots; bool has_null = false;
        if (collect_chain(collect_chain, target, true, top, top == TENZZA_EOP_OR ? TENZZA_EOP_EQUAL : TENZZA_EOP_NOT_EQUAL,
                          lr, ldt, slots, has_null, pcs) && slots.size() >= 3u) {
            ssa_bitset_idx[pc] = static_cast<int32_t>(ssa_bitsets.size());
            ssa_bitsets.push_back({lr, ldt, neg || (top == TENZZA_EOP_AND), has_null, std::move(slots)});
            ssa_bitset_hoisted.push_back(false);
            for (std::size_t apc : pcs) absorbed[apc] = 1u;
        }
    }

    // 2. Constant-divisor Granlund-Montgomery FastDiv detection.
    for (std::size_t pc = 0u; pc < ir.instrs.size(); ++pc) {
        if (absorbed[pc]) continue;
        const auto &ins = ir.instrs[pc];
        const uint8_t op = ins.opcode; const int32_t dt = static_cast<int32_t>(ins.result_dtype);
        const bool is_int_div = (op == TENZZA_EOP_DIVIDE || op == TENZZA_EOP_INT_DIV || op == TENZZA_EOP_MOD) &&
                                (IsInt64OrNarrowerDType(dt) || dt == TENZZA_DTYPE_I128);
        const bool is_dec_div = (op == TENZZA_EOP_DECIMAL_DIV || op == TENZZA_EOP_DECIMAL128_DIV);
        if ((!is_int_div && !is_dec_div) || ins.src0_reg >= kStageMaxRegs || ins.src1_reg >= kStageMaxRegs) continue;
        const int32_t rpc = reg_def_pc[ins.src1_reg];
        if (rpc < 0) continue;
        const auto &ri = ir.instrs[static_cast<std::size_t>(rpc)];
        const int32_t rdt = static_cast<int32_t>(ri.result_dtype);
        if (ri.opcode != TENZZA_EOP_CONSTANT || (ri.flags & kStageInstrFlagConstNull) != 0u || ri.const_slot_idx == kStageNoSlot) continue;
        if (is_int_div && (reg_dtype[ins.src0_reg] != dt || rdt != dt)) continue;
        if (is_dec_div && rdt != TENZZA_DTYPE_I32 && rdt != TENZZA_DTYPE_I64 && rdt != TENZZA_DTYPE_I128) continue;
        const_div_idx[pc] = static_cast<int32_t>(const_divs.size());
        const_divs.push_back({is_dec_div || dt == TENZZA_DTYPE_I128, ri.const_slot_idx, rdt,
                              is_dec_div ? static_cast<int>(std::clamp<int64_t>(ins.imm_i64, -39LL, 39LL)) : 0});
        const_div_hoisted.push_back(false);
    }

    // 3. Static proven_non_null & fail-freedom dataflow propagation.
    for (std::size_t pc = 0u; pc < ir.instrs.size(); ++pc) {
        const auto &ins = ir.instrs[pc]; const uint8_t d = ins.dst_reg, op = ins.opcode;
        if (d >= kStageMaxRegs) continue;
        if (ssa_bitset_idx[pc] >= 0) {
            const auto &pl = ssa_bitsets[static_cast<std::size_t>(ssa_bitset_idx[pc])];
            reg_non_null[d] = reg_non_null[pl.lhs_reg] && !pl.has_null;
            reg_explicit_non_null[d] = reg_explicit_non_null[pl.lhs_reg] && !pl.has_null;
            reg_can_fail[d] = reg_can_fail[pl.lhs_reg];
            continue;
        }
        if (op == TENZZA_EOP_COLUMN && ins.load_id < ir.col_loads.Size()) {
            const auto &c = ir.col_loads.entries[ins.load_id];
            reg_non_null[d] = ColIsProvenNonNull(*this, ins.load_id);
            reg_explicit_non_null[d] = (c.proven_non_null != 0u && reg_non_null[d]);
            reg_can_fail[d] = (c.source_kind == StageSourceKind::INDEXED_GATHER && c.index_reg < kStageMaxRegs && reg_can_fail[c.index_reg]);
            continue;
        }
        if (op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_STRING_PRED_REF) {
            const bool nn = (op == TENZZA_EOP_CONSTANT && (ins.flags & kStageInstrFlagConstNull) == 0u);
            reg_non_null[d] = nn; reg_explicit_non_null[d] = nn; reg_can_fail[d] = false;
            continue;
        }
        const uint8_t m = StageInstrRegOperandMask(op, ins.src1_reg, ins.aux_u8);
        bool all_nn = true, all_enn = true, any_fail = false;
        const uint8_t sr[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
        for (unsigned k = 0u; k < 3u; ++k) {
            if ((m & (1u << k)) == 0u || sr[k] >= kStageMaxRegs) continue;
            all_nn &= reg_non_null[sr[k]]; all_enn &= reg_explicit_non_null[sr[k]]; any_fail |= reg_can_fail[sr[k]];
        }
        const bool op_throws = StageInstrMayThrow(ins);
        reg_can_fail[d] = op_throws || any_fail;
        if (op == TENZZA_EOP_REFERENCE) { reg_non_null[d] = reg_non_null[ins.src0_reg]; reg_explicit_non_null[d] = reg_explicit_non_null[ins.src0_reg]; }
        else if (op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL ||
                 op == TENZZA_EOP_IS_DISTINCT_FROM || op == TENZZA_EOP_IS_NOT_DISTINCT_FROM ||
                 (op >= TENZZA_EOP_IS_TRUE && op <= TENZZA_EOP_IS_NOT_FALSE)) {
            reg_non_null[d] = true; reg_explicit_non_null[d] = all_enn;
        } else if (op == TENZZA_EOP_COALESCE) {
            reg_non_null[d] = reg_non_null[ins.src0_reg] || reg_non_null[ins.src1_reg];
            reg_explicit_non_null[d] = reg_explicit_non_null[ins.src0_reg] || reg_explicit_non_null[ins.src1_reg];
            reg_can_fail[d] = reg_can_fail[ins.src0_reg] || (!reg_non_null[ins.src0_reg] && reg_can_fail[ins.src1_reg]);
        } else if (op == TENZZA_EOP_CASE_WHEN) {
            reg_non_null[d] = reg_non_null[ins.src1_reg] && reg_non_null[ins.src2_reg];
            reg_explicit_non_null[d] = reg_explicit_non_null[ins.src1_reg] && reg_explicit_non_null[ins.src2_reg];
        } else if (!op_throws && op != TENZZA_EOP_NULLIF && op != TENZZA_EOP_TRY_CAST &&
                   op != TENZZA_EOP_DIVIDE && op != TENZZA_EOP_INT_DIV && op != TENZZA_EOP_MOD &&
                   !(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) {
            reg_non_null[d] = all_nn; reg_explicit_non_null[d] = all_enn;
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
        if (type.empty()) return FailCtx(ctx, "SourceBrick: unsupported FLAT dtype");
        if (col.has_nulls != 0u) {
            ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id + "_ok = bitValid(static_cast<" + ConstDevPtr(ctx.dialect, "Word") + ">(d_cols->d_flat[" + id + "u].valid), " + row + "); (void)c" + id + "_ok;\n";
        } else {
            out += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
        }
        EmitFlatTypedValue(ctx, col.dtype, type, id, row, col.has_nulls != 0u, indent, out);
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::FIXED_COMP_REF: {
        const string type = ctx.dialect.ScalarTypeName(col.dtype);
        const uint16_t cs = ctx.comp_slots[load_id];
        if (type.empty() || col.dtype == TENZZA_DTYPE_I128 || cs == kStageInvalidLoadId) {
            return FailCtx(ctx, "SourceBrick: invalid FIXED_COMP_REF dtype or slot");
        }
        ctx.flags.comp_cache = true;
        if (col.has_nulls != 0u) ctx.flags.comp_cfg.need_null = true;
        const string cs_s = to_string(cs);
        if (ctx.force_const_tile && ctx.use_comp_cache && cs < ctx.smem_comp_cols) {
            out += indent + "const FixedCompSegDesc& c" + id + "_seg = s_comp.segs[" + cs_s + "u];\n" + indent +
                   "const bool c" + id + "_ok = (c" + id + "_seg.encoding != 1 && c" + id + "_seg.valid_kind != 1u); (void)c" + id + "_ok;\n" + indent +
                   "Word c" + id + "_raw = 0ULL;\n" + indent + "if (c" + id + "_ok) { if (c" + id + "_seg.encoding == 0) c" + id + "_raw = Word(c" + id + "_seg.const_val);";
            if (ctx.flags.comp_cfg.need_rle) out += " else if (c" + id + "_seg.encoding == 2) c" + id + "_raw = s_comp.rle_single[" + cs_s + "u];";
            if (ctx.flags.comp_cfg.need_bp || ctx.flags.comp_cfg.num_dfor > 0u) out += " else if (c" + id + "_seg.encoding == 3) c" + id + "_raw = s_comp.bp_frame[" + cs_s + "u];";
            out += " }\n";
            EmitCompRawDecode(ctx, col.dtype, type, id, indent, out);
            ctx.col_loaded[load_id] = true;
            return true;
        }
        out += indent + "const CompLoadRes c" + id + "_lr = " +
               ((ctx.use_comp_cache && cs < ctx.smem_comp_cols)
                    ? ("loadCompScalar(d_cols->d_comp[" + cs_s + "u], " + cs_s + "u, " + row + ", s_comp)")
                    : ("loadCompScalarSlow(&d_cols->d_comp[" + cs_s + "u], " + cs_s + "u, " + row + ", nullptr)")) + ";\n";
        out += indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true;" + (ctx.in_row_do_loop ? " active = false; break;" : "") + " }\n";
        out += indent + "const bool c" + id + "_ok = (c" + id + "_lr.ok != 0u) && !local_aborted; (void)c" + id + "_ok;\n" +
               indent + "const Word c" + id + "_raw = c" + id + "_lr.val;\n";
        EmitCompRawDecode(ctx, col.dtype, type, id, indent, out);
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::VARCHAR_DICT_REF:
    case StageSourceKind::VARCHAR_DICT_TRANSIENT: {
        out += indent + "const uint32_t c" + id + "_raw = static_cast<" + ConstDevPtr(ctx.dialect, "uint32_t") + ">(d_cols->d_flat[" + id + "u].data)[" + row + "];\n";
        if (col.has_nulls != 0u) ctx.flags.bit_valid = true;
        out += indent + "const bool c" + id + "_ok = " +
               (col.has_nulls != 0u ? ("(c" + id + "_raw != 0xFFFFFFFFu) && bitValid(static_cast<" + ConstDevPtr(ctx.dialect, "Word") + ">(d_cols->d_flat[" + id + "u].valid), " + row + ")") : string("true")) +
               "; (void)c" + id + "_ok;\n" + indent + "const uint32_t c" + id + "_v = c" + id + "_ok ? c" + id + "_raw : 0u;\n";
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::VARCHAR_SHORT_STR128: {
        ctx.flags.short_str128 = true;
        if (col.has_nulls != 0u) {
            ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id + "_ok = bitValid(static_cast<" + ConstDevPtr(ctx.dialect, "Word") + ">(d_cols->d_flat[" + id + "u].valid), " + row + "); (void)c" + id + "_ok;\n";
        } else {
            out += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
        }
        out += indent + "StageShortStr128 c" + id + "_v{0ULL, 0ULL};\n" + indent +
               "if (!packShortStrKey128(static_cast<" + ConstDevPtr(ctx.dialect, "StageVarcharFlatDesc") + ">(d_cols->d_flat[" + id + "u].data), " + row + ", c" + id + "_ok, c" + id + "_v)) { local_fb = true; local_aborted = true;" +
               (ctx.in_row_do_loop ? " active = false; break;" : "") + " }\n";
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::ROW_ID_ARANGE: {
        const string type = ctx.dialect.ScalarTypeName(col.dtype);
        if (type.empty()) return FailCtx(ctx, "SourceBrick: unsupported ROW_ID_ARANGE dtype");
        out += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n" + indent + "const " + type + " c" + id + "_v = static_cast<" + type + ">(" + row + ");\n";
        ctx.col_loaded[load_id] = true;
        return true;
    }
    case StageSourceKind::INDEXED_GATHER: {
        if (col.index_reg >= kStageMaxRegs) return FailCtx(ctx, "SourceBrick: INDEXED_GATHER invalid index_reg");
        if (!ctx.reg_emitted[col.index_reg]) {
            if (ctx.reg_def_pc[col.index_reg] < 0) return FailCtx(ctx, "SourceBrick: INDEXED_GATHER index_reg not emitted");
            if (!ComputeBrick::EmitExprCone(ctx, col.index_reg, indent, out)) return false;
        }
        const auto tgt = static_cast<StageSourceKind>(col.gather_target_kind);
        const bool is_dict = (tgt == StageSourceKind::VARCHAR_DICT_REF || tgt == StageSourceKind::VARCHAR_DICT_TRANSIENT);
        const string type = is_dict ? "uint32_t" : ctx.dialect.ScalarTypeName(col.dtype);
        if (type.empty()) return FailCtx(ctx, "SourceBrick: unsupported INDEXED_GATHER dtype");
        const string irn = "r" + to_string(col.index_reg);
        const int32_t idt = ctx.reg_dtype[col.index_reg];
        out += indent + "/* INDEXED_GATHER table=" + to_string(col.source_table_id) + " col=" + to_string(col.orig_col_idx) + " via " + irn + " */\n";
        const string ic = IsUnsignedIntDType(idt)
            ? (idt == TENZZA_DTYPE_U32 ? ("(" + irn + ".value != 0xFFFFFFFFu)") : idt == TENZZA_DTYPE_U64 ? ("(" + irn + ".value != ~0ULL)") : string("true"))
            : ("(Int(" + irn + ".value) >= 0LL)");
        const bool fast_idx = (col.proven_non_null != 0u && ctx.reg_non_null[col.index_reg] && !ctx.reg_can_fail[col.index_reg]);
        out += indent + "const bool c" + id + "_idx_ok = " + (fast_idx ? ic : (irn + ".valid && !" + irn + ".failed && " + ic)) + ";\n";
        out += indent + "const Word c" + id + "_grow = c" + id + "_idx_ok ? " + (IsUnsignedIntDType(idt) ? ("Word(" + irn + ".value)") : ("Word(Int(" + irn + ".value))")) + " : 0ULL;\n";
        if (tgt == StageSourceKind::FIXED_COMP_REF) {
            const uint16_t cs = ctx.comp_slots[load_id];
            if (cs == kStageInvalidLoadId || col.dtype == TENZZA_DTYPE_I128) return FailCtx(ctx, "SourceBrick: INDEXED_GATHER FIXED_COMP_REF invalid");
            ctx.flags.comp_cache = true;
            if (col.has_nulls != 0u) ctx.flags.comp_cfg.need_null = true;
            const string cs_s = to_string(cs);
            out += indent + "const CompLoadRes c" + id + "_lr = c" + id + "_idx_ok ? loadCompScalarSlow(&d_cols->d_comp[" + cs_s + "u], " + cs_s + "u, c" + id + "_grow, nullptr) : CompLoadRes{0ULL, 0u, 0u};\n";
            out += indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true;" + (ctx.in_row_do_loop ? " active = false; break;" : "") + " }\n";
            out += indent + "const bool c" + id + "_ok = c" + id + "_idx_ok && (c" + id + "_lr.ok != 0u) && !local_aborted; (void)c" + id + "_ok;\n";
            out += indent + "const Word c" + id + "_raw = c" + id + "_lr.val;\n";
            EmitCompRawDecode(ctx, col.dtype, type, id, indent, out);
        } else if (is_dict) {
            out += indent + "const uint32_t c" + id + "_raw = (c" + id + "_idx_ok && d_cols->d_flat[" + id + "u].data) ? static_cast<" + ConstDevPtr(ctx.dialect, "uint32_t") + ">(d_cols->d_flat[" + id + "u].data)[c" + id + "_grow] : 0xFFFFFFFFu;\n";
            if (col.has_nulls != 0u) ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id + "_ok = c" + id + "_idx_ok && (c" + id + "_raw != 0xFFFFFFFFu)" +
                   (col.has_nulls != 0u ? (" && bitValid(static_cast<" + ConstDevPtr(ctx.dialect, "Word") + ">(d_cols->d_flat[" + id + "u].valid), c" + id + "_grow)") : string()) + "; (void)c" + id + "_ok;\n";
            out += indent + "const uint32_t c" + id + "_v = c" + id + "_ok ? c" + id + "_raw : 0u;\n";
        } else {
            if (col.has_nulls != 0u) ctx.flags.bit_valid = true;
            out += indent + "const bool c" + id + "_ok = c" + id + "_idx_ok && (d_cols->d_flat[" + id + "u].data != nullptr)" +
                   (col.has_nulls != 0u ? (" && bitValid(static_cast<" + ConstDevPtr(ctx.dialect, "Word") + ">(d_cols->d_flat[" + id + "u].valid), c" + id + "_grow)") : string()) + "; (void)c" + id + "_ok;\n";
            EmitFlatTypedValue(ctx, col.dtype, type, id, "c" + id + "_grow", true, indent, out);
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
        const string bslot = to_string(il.const_base_slot), nval = to_string(il.num_values);
        const string v0 = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u]"), vj = NarrowCastFromU64Expr(il.dtype, "d_consts[" + bslot + "u + _j]");
        setup_out += "        { " + btype + " _lo = " + v0 + "; for (uint32_t _j = 1u; _j < " + nval + "u; ++_j) { const " + btype + " _v = " + vj + "; if (_v < _lo) _lo = _v; }\n"
                     "          Word _mk = 0ULL; for (uint32_t _j = 0u; _j < " + nval + "u; ++_j) { const Word _off = Word(" + vj + ") - Word(_lo); if (_off < 64ULL) _mk |= (1ULL << _off); }\n"
                     "          s_in" + k + "_base = _lo; s_in" + k + "_mask = _mk; }\n";
        reg_load_out += "    const " + btype + " in" + k + "_base = s_in" + k + "_base; const Word in" + k + "_mask = s_in" + k + "_mask;\n";
        ctx.in_list_bitset_ready[i] = true;
    }
    if (has_any_bitset) setup_out += "    }\n";
    if (!ctx.ssa_bitsets.empty() || !ctx.const_divs.empty()) {
        std::vector<uint8_t> need_pc;
        CollectReachablePcs(ctx, need_pc);
        for (std::size_t pc = 0u; pc < ctx.ir.instrs.size(); ++pc) {
            if (!need_pc[pc]) continue;
            if (const int32_t bi = ctx.ssa_bitset_idx[pc]; bi >= 0 && !ctx.ssa_bitset_hoisted[static_cast<std::size_t>(bi)]) {
                ctx.flags.in_bitset = true;
                EmitSsaBitsetInit(ctx.dialect, ctx.ssa_bitsets[static_cast<std::size_t>(bi)], pc, "    ", reg_load_out);
                ctx.ssa_bitset_hoisted[static_cast<std::size_t>(bi)] = true;
            }
            if (const int32_t di = ctx.const_div_idx[pc]; di >= 0 && !ctx.const_div_hoisted[static_cast<std::size_t>(di)]) {
                const auto &dp = ctx.const_divs[static_cast<std::size_t>(di)];
                (dp.is_128 ? ctx.flags.fast_div128 : ctx.flags.fast_div) = true;
                EmitConstDivInit(ctx.dialect, dp, pc, "    ", reg_load_out);
                ctx.const_div_hoisted[static_cast<std::size_t>(di)] = true;
            }
        }
    }
    if (smem_bytes_out != nullptr) *smem_bytes_out += smem_bytes;
    return true;
}

bool FilterBrick::ShouldUseLaneRefill(const StageIR &ir) noexcept {
    if (ir.filters.empty() && ir.has_input_filter_bitmask == 0u) return false;
    if (!ir.probes.empty() || ir.instrs.size() >= 12u) return true;
    for (const auto &c : ir.col_loads.entries) if (c.source_kind == StageSourceKind::INDEXED_GATHER) return true;
    return false;
}

void FilterBrick::EmitLaneRefillDecl(BrickEmitContext &ctx, std::string &decls_out, uint32_t *smem_bytes_out) {
    ctx.flags.lane_refill = true;
    decls_out += "    " + ctx.dialect.SharedDecl("LaneRefillSmem", "s_refill") + "\n";
    if (smem_bytes_out != nullptr) *smem_bytes_out += 2084u;
}

void FilterBrick::EmitLaneRefillPush(BrickEmitContext &ctx, const std::string &active_var, const std::string &row_off_expr,
                                     const std::string &count_var, const std::string &indent, std::string &out) {
    ctx.flags.lane_refill = true;
    out += indent + "const uint32_t " + count_var + " = laneRefillPush(s_refill, " + active_var + ", " + row_off_expr + ", tid);\n";
}

void FilterBrick::EmitLaneRefillPop(BrickEmitContext &ctx, const std::string &take_expr, const std::string &indent, std::string &out) {
    ctx.flags.lane_refill = true;
    out += indent + "laneRefillPop(s_refill, " + take_expr + ", tid);\n";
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

    if (!ColIsProvenNonNull(ctx, lid)) {
        out += indent + "if (!c" + id + "_ok) " + rej + "\n";
    }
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

    case StageFilterKind::INLINE_STR_PRED:
        if (clause.in_list_idx >= ctx.ir.inline_str_preds.size()) return FailCtx(ctx, "FilterBrick: INLINE_STR_PRED index out of range");
        return (ctx.ir.inline_str_preds[clause.in_list_idx].kind == StageInlineStrPredKind::DICT_BITMAP)
                   ? DictBitmapPredBrick::EmitClause(ctx, clause_idx, clause.in_list_idx, active_var, indent, out)
                   : FlatShortStrPredBrick::EmitClause(ctx, clause_idx, clause.in_list_idx, active_var, indent, out);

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
        if (!ColIsProvenNonNull(ctx, il.load_id)) {
            out += indent + "if (!c" + lid + "_ok) " + rej + "\n";
        }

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
        if (ctx.reg_can_fail[clause.pred_reg]) {
            out += indent + "if (" + pname + ".failed) { local_ovf = true; local_aborted = true; " +
                   active_var + " = false; break; }\n";
        }
        if (ctx.reg_explicit_non_null[clause.pred_reg]) {
            out += indent + "if (!" + pname + ".value) " + rej + "\n";
        } else {
            out += indent + "if (!" + pname + ".valid || !" + pname + ".value) " + rej + "\n";
        }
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

    // Fast path: general SSA IN / NOT IN / NOT(IN) via InBitset64 (with 3VL NULL parity).
    const int32_t bi = ctx.ssa_bitset_idx[instr_idx];
    if (bi >= 0) {
        const auto &pl = ctx.ssa_bitsets[static_cast<std::size_t>(bi)];
        if (pl.lhs_reg >= kStageMaxRegs || !ctx.reg_emitted[pl.lhs_reg]) {
            return FailCtx(ctx, "ComputeBrick: SSA InBitset64 lhs_reg not emitted");
        }
        ctx.flags.in_bitset = true;
        const string pid = to_string(instr_idx);
        if (!ctx.ssa_bitset_hoisted[static_cast<std::size_t>(bi)]) {
            EmitSsaBitsetInit(ctx.dialect, pl, instr_idx, indent, out);
        }
        const string lname = "r" + to_string(pl.lhs_reg);
        const string hit = "evalInSet64(sbs" + pid + ", " + lname + ".value, d_consts, sbs" +
                           pid + "_slots, " + to_string(pl.const_slots.size()) + "u)";
        string body;
        if (pl.has_null) {
            body = "(" + hit + ") ? good(static_cast<Byte>(" + (pl.negated ? "0" : "1") +
                   ")) : missing<Byte>()";
        } else {
            body = "good(static_cast<Byte>(" + string(pl.negated ? "!" : "") + hit + "))";
        }
        if (!ctx.reg_non_null[pl.lhs_reg]) body = "(" + lname + ".valid) ? (" + body + ") : missing<Byte>()";
        if (ctx.reg_can_fail[pl.lhs_reg]) body = "depend((" + body + "), (" + lname + ".failed))";
        out += indent + "const auto r" + to_string(ins.dst_reg) + " = " + body + ";\n";
        ctx.reg_emitted[ins.dst_reg] = true;
        ctx.reg_dtype[ins.dst_reg] = dt;
        return true;
    }

    const bool is_short_str = is_varchar_reg && op == TENZZA_EOP_COLUMN &&
                              ins.load_id < ctx.ir.col_loads.Size() &&
                              ctx.ir.col_loads.entries[ins.load_id].source_kind == StageSourceKind::VARCHAR_SHORT_STR128;
    const string type = is_short_str ? "StageShortStr128" : (is_varchar_reg ? "uint32_t" : ctx.dialect.ScalarTypeName(dt));
    if (is_short_str) ctx.flags.short_str128 = true;
    if (type.empty()) {
        return FailCtx(ctx, "ComputeBrick: empty ScalarTypeName");
    }

    const int32_t di = ctx.const_div_idx[instr_idx];
    const uint8_t use = (di >= 0) ? 1u : StageInstrRegOperandMask(op, ins.src1_reg, ins.aux_u8);
    const uint8_t ops[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
    string names[3], vals[3], valid, failed;
    int32_t sdts[3] = {-1, -1, -1};
    bool all_ops_non_null = true;
    bool any_op_can_fail = false;
    for (unsigned p = 0u; p < 3u; ++p) {
        if ((use & (1u << p)) == 0u) continue;
        if (ops[p] >= kStageMaxRegs || !ctx.reg_emitted[ops[p]]) {
            return FailCtx(ctx, "ComputeBrick: operand register not emitted before use");
        }
        sdts[p] = ctx.reg_dtype[ops[p]];
        names[p] = "r" + to_string(ops[p]);
        vals[p] = names[p] + ".value";
        if (!ctx.reg_non_null[ops[p]]) {
            all_ops_non_null = false;
            if (!valid.empty()) valid += " && ";
            valid += names[p] + ".valid";
        }
        if (ctx.reg_can_fail[ops[p]]) {
            any_op_can_fail = true;
            if (!failed.empty()) failed += " || ";
            failed += names[p] + ".failed";
        }
    }
    if (di >= 0 && ins.src1_reg < kStageMaxRegs) sdts[1] = ctx.reg_dtype[ins.src1_reg];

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
        rhs = is_short_str ? ("Cell<StageShortStr128>{c" + cid + "_v, c" + cid + "_ok, false}")
                           : ("Cell<" + type + ">{static_cast<" + type + ">(c" + cid + "_v), c" + cid + "_ok, false}");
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
        strict = false;
        rhs = first;
        break;
    case TENZZA_EOP_CASE_WHEN:
        if (sdts[0] != TENZZA_DTYPE_BOOL || sdts[1] != dt || sdts[2] != dt) {
            return FailCtx(ctx, "ComputeBrick: CASE_WHEN requires BOOL condition and matching branch dtypes");
        }
        strict = false;
        failed = ctx.reg_can_fail[ins.src0_reg] ? (first + ".failed") : string();
        rhs = (ctx.reg_non_null[ins.src0_reg] ? ("(" + left + ")") : ("(" + first + ".valid && " + left + ")")) +
              " ? " + second + " : " + names[2];
        break;
    case TENZZA_EOP_COALESCE:
        if (sdts[0] != dt || sdts[1] != dt) {
            return FailCtx(ctx, "ComputeBrick: COALESCE operand dtype mismatch");
        }
        strict = false;
        failed = ctx.reg_can_fail[ins.src0_reg] ? (first + ".failed") : string();
        rhs = ctx.reg_non_null[ins.src0_reg] ? first : (first + ".valid ? " + first + " : " + second);
        break;
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR: {
        if (dt != TENZZA_DTYPE_BOOL || sdts[0] != TENZZA_DTYPE_BOOL || sdts[1] != TENZZA_DTYPE_BOOL) {
            return FailCtx(ctx, "ComputeBrick: AND/OR requires BOOL operands and BOOL result");
        }
        strict = false;
        const bool is_or = (op == TENZZA_EOP_OR);
        if (all_ops_non_null) {
            rhs = mk_good("(" + left + (is_or ? " || " : " && ") + right + ")");
        } else {
            const string t = is_or ? "" : "!";
            const string both_v = first + ".valid && " + second + ".valid";
            rhs = "((" + first + ".valid && " + t + left + ") || (" + second + ".valid && " + t +
                  right + ")) ? " + mk_good(is_or ? "1" : "0") + " : ((" + both_v + ") ? " +
                  mk_good(is_or ? "0" : "1") + " : " + null_v + ")";
        }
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
        if (all_ops_non_null) {
            rhs = mk_good(cmp + (op == TENZZA_EOP_IS_DISTINCT_FROM ? " != 0" : " == 0"));
        } else {
            rhs = mk_good(string(op == TENZZA_EOP_IS_DISTINCT_FROM ? "!(" : "(") + first +
                          ".valid == " + second + ".valid && (!" + first + ".valid || " + cmp +
                          " == 0))");
        }
        break;
    case TENZZA_EOP_NULLIF:
        if (sdts[0] != dt || sdts[1] != dt) {
            return FailCtx(ctx, "ComputeBrick: NULLIF operand dtype mismatch");
        }
        strict = false;
        ctx.flags.compare = true;
        rhs = (all_ops_non_null ? ("(" + cmp + " == 0)") : ("(" + first + ".valid && " + second + ".valid && " + cmp + " == 0)")) +
              " ? " + null_v + " : " + first;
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
                const string fcast = (ctx.dialect.Kind() == DialectKind::METAL) ? "float(" : "double(";
                const string l_dbl = (sdts[0] == TENZZA_DTYPE_I128) ? ("wideToDouble(" + left + ")") : (fcast + left + ")");
                const string r_dbl = (sdts[1] == TENZZA_DTYPE_I128) ? ("wideToDouble(" + right + ")") : (fcast + right + ")");
                rhs = mk_good(ctx.dialect.CanonicalizeNaNExpr(
                    dt, type + "(" + l_dbl + ") / " + type + "(" + r_dbl + ")"));
            } else if (op == TENZZA_EOP_MOD) {
                if (sdts[0] != dt || sdts[1] != dt) {
                    return FailCtx(ctx, "ComputeBrick: float MOD requires matching operand dtypes");
                }
                rhs = "(" + right + " == 0) ? " + null_v + " : " +
                      mk_good(string((dt == TENZZA_DTYPE_F32 && ctx.dialect.Kind() != DialectKind::METAL) ? "fmodf(" : "fmod(") + left + ", " + right + ")");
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
            } else if (di >= 0) {
                ctx.flags.fast_div128 = true;
                if (!ctx.const_div_hoisted[static_cast<std::size_t>(di)]) {
                    EmitConstDivInit(ctx.dialect, ctx.const_divs[static_cast<std::size_t>(di)], instr_idx, indent, out);
                }
                rhs = "fastInt128DivMod(" + left + ", fdiv" + to_string(instr_idx) + ", " +
                      string(op == TENZZA_EOP_MOD ? "true" : "false") + ")";
            } else {
                rhs = "int128DivMod(" + left + ", " + right + ", " +
                      string(op == TENZZA_EOP_MOD ? "true" : "false") + ")";
            }
        } else {
            if (sdts[0] != dt || sdts[1] != dt) {
                return FailCtx(ctx, "ComputeBrick: integer arithmetic requires matching operand dtypes");
            }
            if (di >= 0 && (op == TENZZA_EOP_DIVIDE || op == TENZZA_EOP_INT_DIV || op == TENZZA_EOP_MOD)) {
                ctx.flags.fast_div = true;
                if (!ctx.const_div_hoisted[static_cast<std::size_t>(di)]) {
                    EmitConstDivInit(ctx.dialect, ctx.const_divs[static_cast<std::size_t>(di)], instr_idx, indent, out);
                }
                rhs = "fastDivModInt<" + type + ", " + code + ">(static_cast<" + type + ">(" + left +
                      "), fdiv" + to_string(instr_idx) + ")";
            } else {
                // Strictly honor exact result_dtype width for narrow/64-bit checked arithmetic.
                ctx.flags.int_arith = true;
                rhs = "arithmetic<" + type + ", " + code + ">(static_cast<" + type + ">(" + left +
                      "), static_cast<" + type + ">(" + right + "))";
            }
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
        if (is_div && di >= 0) {
            ctx.flags.fast_div128 = true;
            if (!ctx.const_div_hoisted[static_cast<std::size_t>(di)]) {
                EmitConstDivInit(ctx.dialect, ctx.const_divs[static_cast<std::size_t>(di)], instr_idx, indent, out);
            }
            rhs = "fastFixedDiv<" + type + ">(Wide(" + left + "), fdiv" + to_string(instr_idx) +
                  ", " + to_string(w) + ", " + to_string(sh) + ")";
        } else {
            rhs = "fixed<" + type + ">(" + to_string(act) + ", Wide(" + left + "), Wide(" + right +
                  "), " + to_string(w) + ", " + to_string(sh) + ")";
        }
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
                              : (string((dt == TENZZA_DTYPE_F32 && ctx.dialect.Kind() != DialectKind::METAL) ? "fabsf(" : "fabs(") + left + ")"));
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
        if (dt == TENZZA_DTYPE_F32 && ctx.dialect.Kind() != DialectKind::METAL) fn += "f";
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

    if (strict && !all_ops_non_null) {
        rhs = "(" + valid + ") ? (" + rhs + ") : " + null_v;
    }
    if (!failed.empty() && any_op_can_fail) {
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
        const int32_t bi = ctx.ssa_bitset_idx[static_cast<std::size_t>(pc)];
        if (bi >= 0) {
            const uint8_t lr = ctx.ssa_bitsets[static_cast<std::size_t>(bi)].lhs_reg;
            if (lr < kStageMaxRegs && !ctx.reg_emitted[lr]) worklist.push_back(lr);
            continue;
        }
        if (ctx.const_div_idx[static_cast<std::size_t>(pc)] >= 0) {
            if (ins.src0_reg < kStageMaxRegs && !ctx.reg_emitted[ins.src0_reg]) worklist.push_back(ins.src0_reg);
            continue;
        }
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
